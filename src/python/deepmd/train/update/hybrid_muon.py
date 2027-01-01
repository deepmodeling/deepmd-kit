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
    replace,
)
from typing import (
    TYPE_CHECKING,
    Any,
)

import torch
from torch.optim.optimizer import (
    Optimizer,
)

from deepmd.config.optimization import (
    validate_update_coefficients,
)
from deepmd.execution.kernels.train.muon import (
    ADAM_EPS,
    MuonGroup,
    MuonKernels,
    MuonMatrix,
    damping,
)

from .optimizer_state import (
    checkpoint_scalar,
    validate_moments,
    validate_row_steps,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterable,
        Sequence,
    )


_GradientSignature = tuple[int, ...]
_MatrixShape = tuple[int, int, int]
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
    banks: list[tuple[torch.Tensor, str, _MatrixShape | None]]


def _compute_muon_nesterov_updates(
    gradients: list[torch.Tensor],
    momentum_buffers: list[torch.Tensor],
    momentum: float,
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

    Returns
    -------
    list[torch.Tensor]
        Nesterov-style Muon updates with the same shapes as ``gradients``.
    """
    # Scaling the endpoints keeps their difference finite for gradients
    # of opposite sign near the dtype limit. FP16 interpolation already
    # computes this difference in FP32 and can retain subnormal endpoints.
    scales = [1.0 if g.dtype == torch.float16 else 0.5 for g in gradients]
    if len(gradients) > 1:
        inverse = [1.0 / scale for scale in scales]
        scaled = torch._foreach_mul(gradients, scales)
        torch._foreach_mul_(momentum_buffers, scales)
        torch._foreach_lerp_(momentum_buffers, scaled, 1.0 - momentum)
        updates = torch._foreach_lerp(scaled, momentum_buffers, momentum)
        torch._foreach_mul_(momentum_buffers, inverse)
        torch._foreach_mul_(updates, inverse)
        return list(updates)
    updates = []
    for buf, grad, scale in zip(momentum_buffers, gradients, scales, strict=True):
        scaled = grad * scale
        buf.mul_(scale).lerp_(scaled, 1.0 - momentum)
        updates.append(torch.lerp(scaled, buf, momentum).div_(scale))
        buf.div_(scale)
    return updates


def parameter_roles(module: torch.nn.Module) -> tuple[str, ...]:
    """Resolve module declarations in the unique parameter order before sharding.

    Each owner yields pairs of live tensors and roles from ``parameter_roles()``.
    Sparse input projections use AdamW on matrices, including singleton tables.
    Explicit Adam declarations protect biases and normalization scales within
    those projections. Within a single model, AdamW declarations take
    precedence over Adam declarations on the same parameter.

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
    state: dict[str, Any], slot: int, matrix: tuple[int, int, int] | None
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


def shared_parameter_roles(models: torch.nn.ModuleDict, mode: str) -> tuple[str, ...]:
    """Require all task references to a shared weight to agree on its update.

    Resolve declarations inside each model before comparing the algorithms.
    A Muon candidate without a supported matrix view uses AdamW, so it can
    share a weight with an explicit AdamW projection in that mode.
    """
    resolved: dict[torch.Tensor, tuple[str, str]] = {}
    for key, model in models.items():
        declared = dict(zip(model.parameters(), parameter_roles(model), strict=True))
        for name, parameter in model.named_parameters():
            role, _ = _route(parameter, mode, declared)
            first, expected = resolved.setdefault(parameter, (key, role))
            if role != expected:
                raise ValueError(
                    f"Conflicting HybridMuon updates for shared parameter {name!r}: "
                    f"task {first!r} uses {expected}, task {key!r} uses {role}."
                )
    return tuple(resolved[p][1] for p in models.parameters())


def _validate_options(group: dict[str, Any]) -> None:
    required = {
        "muon_mode",
        "adam_betas",
        "momentum",
        "weight_decay",
        "lr_adjust",
        "lr_adjust_coeff",
    }
    if not required.issubset(group):
        raise ValueError("Expected a HybridMuon optimizer parameter group")
    _validate_mode(group["muon_mode"])
    validate_update_coefficients(
        momentum=group["momentum"],
        weight_decay=group["weight_decay"],
        lr_adjust=group["lr_adjust"],
        lr_adjust_coeff=group["lr_adjust_coeff"],
        adam_betas=group["adam_betas"],
    )


def validate_muon_group(
    parameters: Iterable[torch.Tensor],
    roles: dict[torch.Tensor, str] | None,
    group: dict[str, Any],
    state: dict[int, dict[str, Any]],
    selected_rows: dict[torch.Tensor, tuple[int, ...]] | None = None,
) -> None:
    """Match saved slots to their update rules before loading or partitioning."""
    _validate_options(group)
    shared = _validate_clock(group)
    for parameter, slot in zip(parameters, group["params"], strict=True):
        if slot not in state:
            continue
        _, matrix = _route(parameter, group["muon_mode"], roles)
        _check_moments(state[slot], slot, matrix)
        validate_moments(parameter, slot, state[slot])
        if matrix is not None:
            if group.get("magma_muon", True) and "magma_score" not in state[slot]:
                raise ValueError(f"Missing Magma scores for HybridMuon slot {slot}")
            continue
        if selected_rows is not None and parameter in selected_rows:
            values = state[slot]
            validate_row_steps(parameter, slot, values)
            for name in _CORRECTION_KEYS:
                clock = values.get(name)
                if (
                    not isinstance(clock, torch.Tensor)
                    or clock.shape != values["step"].shape
                    or not ((clock >= 0) & (clock <= 1)).all()
                    or not torch.equal(clock > 0, values["step"] > 0)
                ):
                    raise ValueError(
                        f"Invalid row corrections for HybridMuon slot {slot}"
                    )
            continue
        if not _validate_clock(state[slot], slot) and not shared:
            raise ValueError(f"HybridMuon Adam slot {slot} is missing its clock")


def _validate_clock(record: dict[str, Any], slot: int | None = None) -> bool:
    """Validate the paired corrections or powers of a populated Adam clock."""
    label = "group" if slot is None else "per-parameter"
    powers = _POWER_KEYS if slot is None else _PARAMETER_POWER_KEYS
    formats = ((_CORRECTION_KEYS, "correction"), (powers, "power"))
    clocks = [entry for entry in formats if not record.keys().isdisjoint(entry[0])]
    if not clocks:
        return False
    if len(clocks) > 1:
        raise ValueError(
            f"HybridMuon {label} Adam clock contains both corrections and powers"
        )
    keys, kind = clocks[0]
    if not set(keys) <= record.keys():
        raise ValueError(
            f"HybridMuon checkpoint contains an incomplete {label} Adam {kind}"
        )
    for key in keys:
        field = f"HybridMuon {key}" + ("" if slot is None else f" for slot {slot!r}")
        value = checkpoint_scalar(record[key], field)
        if not (0 < value <= 1 if keys == _CORRECTION_KEYS else 0 <= value < 1):
            raise ValueError(f"Invalid {field}: {value}")
    return True


def _restore_clock(
    record: dict[str, Any],
    powers: tuple[str, str],
    device: torch.device,
) -> None:
    """Convert historical powers to the FP32 correction on the owning device."""
    for key, power in zip(_CORRECTION_KEYS, powers, strict=True):
        if power in record:
            record[key] = 1.0 - record.pop(power)
        if key in record:
            record[key] = torch.as_tensor(
                record[key], dtype=torch.float32, device=device
            )


class HybridMuonOptimizer(Optimizer):
    """
    Combine Muon matrix updates with Adam and AdamW.

    Bind the owning modules' roles with :meth:`bind_parameters` before
    restoring optimizer state or taking a step. Without a binding, the
    effective shape alone selects the update. Parameter groups are fixed
    once roles are bound or the first update builds a routing plan.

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
        self._roles: dict[torch.Tensor, str] | None = None
        self._selected_rows: dict[torch.Tensor, tuple[int, ...]] = {}
        self._routing: list[_Routing] = []
        super().__init__(params, defaults)

        self._multiple_tasks = False
        self._kernels = MuonKernels(flash=flash_muon, use_cuda_graph=use_cuda_graph)
        self._next_grad_scale: torch.Tensor | None = None
        self._skip_update: torch.Tensor | None = None
        self._parameters: tuple[torch.Tensor, ...] = ()
        self._adam_ones: dict[torch.device, torch.Tensor] = {}
        self._adam_param_indices: frozenset[int] = frozenset()
        self._adam_signature: _GradientSignature | None = None
        self._per_parameter_adam_clock = False
        self._clocks_initialized = False

    def add_param_group(self, param_group: dict[str, Any]) -> None:
        """Register a parameter group before binding the update plan."""
        if self._roles is not None or self._routing:
            raise RuntimeError("Cannot add a parameter group after binding HybridMuon")
        _validate_options({**self.defaults, **param_group})
        super().add_param_group(param_group)

    def bind_parameters(
        self,
        parameters: Iterable[torch.Tensor],
        roles: Sequence[str],
        *,
        multiple_tasks: bool = False,
        selected_rows: dict[torch.Tensor, tuple[int, ...]] | None = None,
    ) -> None:
        """Bind the ordered declarations to the live distributed parameters.

        ZeRO assigns a subset of slots to each optimizer and may reorder
        them. Parameter identity determines ownership across partitions.
        """
        self._roles = dict(zip(parameters, roles, strict=True))
        self._multiple_tasks = multiple_tasks
        self._selected_rows = {} if selected_rows is None else selected_rows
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
            validate_muon_group(
                live["params"],
                self._roles,
                saved,
                state_dict["state"],
                self._selected_rows,
            )
        super().load_state_dict(state_dict)
        # The base loader casts floating state to the parameter dtype.
        # Only Muon momentum follows the parameter. The other slots preserve
        # the FP32 checkpoint values even for lower-precision parameters.
        for group, saved in zip(
            self.param_groups, state_dict["param_groups"], strict=True
        ):
            group.setdefault("enable_gram", True)
            group.setdefault("magma_muon", True)
            if group["params"]:
                _restore_clock(group, _POWER_KEYS, group["params"][0].device)
            for p, key in zip(group["params"], saved["params"], strict=True):
                state = self.state.get(p, {})
                for name, value in state.items():
                    if not isinstance(value, torch.Tensor):
                        continue
                    source = state_dict["state"][key][name]
                    dtype = p.dtype if name == "momentum_buffer" else torch.float32
                    # Same-device loads can retain the caller's live state tensor.
                    if value is source or value.dtype != dtype:
                        value = source.to(device=p.device, dtype=dtype, copy=True)
                    state[name] = value.contiguous()
                _restore_clock(state, _PARAMETER_POWER_KEYS, p.device)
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
            banks = []
            adam = []
            adamw = []
            for p in group["params"]:
                # A bound training run fixes trainability, including across
                # delayed task activation. Keep the full checkpoint slot order.
                if not p.numel() or (self._roles is not None and not p.requires_grad):
                    continue
                role, matrix = _route(p, group["muon_mode"], self._roles)
                if p in self._selected_rows:
                    banks.append((p, role, matrix))
                    continue
                if matrix is None:
                    adam_indices.append(len(parameters))
                    target = adam if role == "adam" else adamw
                    target.append(p)
                else:
                    matrices.append((p, matrix))
                parameters.append(p)
            capacity = sum(p.numel() for p, _ in matrices)
            self._routing.append(_Routing(adam, adamw, matrices, capacity, banks))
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
        # Weight one gradient factor before multiplying. The weighted
        # second moment can fit in FP32 even when the raw square does not.
        if len(exp_avgs) > 1:
            torch._foreach_lerp_(exp_avgs, grads_fp32, 1.0 - beta1)
            torch._foreach_mul_(exp_avg_sqs, beta2)
            weighted = torch._foreach_mul(grads_fp32, 1.0 - beta2)
            torch._foreach_addcmul_(exp_avg_sqs, weighted, grads_fp32)
        else:
            for avg, sq, g in zip(exp_avgs, exp_avg_sqs, grads_fp32, strict=True):
                avg.lerp_(g, 1.0 - beta1)
                sq.mul_(beta2).addcmul_(g * (1.0 - beta2), g)

    def _weight_decay_inplace(
        self,
        params: list[torch.Tensor],
        factor: torch.Tensor,
    ) -> None:
        """Apply multiplicative weight decay, foreach-accelerated when safe.

        ``factor`` is a 0-dim device tensor (``1 - lr * weight_decay``), so
        the decay follows the learning-rate schedule inside a captured graph.
        """
        if len(params) > 1:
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

    def _adam_one(self, device: torch.device) -> torch.Tensor:
        """Return the cached scalar target for Adam correction recurrences."""
        one = self._adam_ones.get(device)
        if one is None:
            one = torch.ones((), dtype=torch.float32, device=device)
            self._adam_ones[device] = one
        return one

    def _advance_clocks(
        self, active: MuonGroup, skip: torch.Tensor | None = None
    ) -> None:
        """Accumulate 1 - beta**t with the same interpolation weight as the moment."""
        one = self._adam_one(active.adam[0].device)
        for clocks, beta in zip(
            active.corrections, active.group["adam_betas"], strict=True
        ):
            weight = 1.0 - beta
            if skip is not None:
                weight = torch.where(skip, 0.0, weight)
            if not self._per_parameter_adam_clock:
                clocks[0].lerp_(one, weight)
            elif len(clocks) > 1:
                weights = weight if skip is None else [weight] * len(clocks)
                torch._foreach_lerp_(clocks, [one] * len(clocks), weights)
            else:
                for clock in clocks:
                    clock.lerp_(one, weight)

    def _adam_apply_updates(self, active: MuonGroup) -> None:
        """Apply the Adam increment with group or per-parameter corrections."""
        params = active.adam
        exp_avgs, exp_avg_sqs = active.averages, active.squares
        bias_correction1, bias_correction2 = active.corrections
        group, lr_factor = active.group, active.adam_factor
        if len(params) > 1:
            if self._per_parameter_adam_clock:
                step_sizes = torch._foreach_reciprocal(bias_correction1)
                torch._foreach_mul_(step_sizes, group["lr_device"] * lr_factor)
                root = torch._foreach_sqrt(bias_correction2)
            else:
                step_size = group["lr_device"] * (lr_factor / bias_correction1[0])
                root = bias_correction2[0].sqrt()
            denom = torch._foreach_sqrt(exp_avg_sqs)
            torch._foreach_div_(denom, root)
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

        for p, avg, sq, c1, c2 in zip(
            params,
            exp_avgs,
            exp_avg_sqs,
            bias_correction1,
            bias_correction2,
            strict=True,
        ):
            step_size = group["lr_device"] * (lr_factor / c1)
            denom = sq.sqrt().div_(c2.sqrt()).add_(ADAM_EPS)
            delta = (avg / denom).mul_(step_size)
            p.add_(delta.to(p.dtype), alpha=-1)

    @staticmethod
    def attach_shard_clocks(
        state: dict[int, Any], groups: list[dict[str, Any]]
    ) -> None:
        """Attach each shard's Adam corrections to its serialized moments.

        A change of active parameters can split the clock on only one rank.
        The group on that rank no longer represents the other shards. All
        slots on a shared clock reference the same two CPU tensors in transit.
        """
        for group in groups:
            for index in group["params"]:
                slot = state.get(index)
                if not slot or "exp_avg" not in slot:
                    continue
                if "bias_correction1" not in slot:
                    for key in _CORRECTION_KEYS:
                        slot[key] = group[key]

    @staticmethod
    def merge_shard_clocks(state: dict[int, Any], groups: list[dict[str, Any]]) -> None:
        """Keep a shared checkpoint clock only when every initialized slot agrees."""
        for group in groups:
            slots = [
                state[i]
                for i in group["params"]
                if "exp_avg" in state.get(i, {}) and "step" not in state[i]
            ]
            for key in _CORRECTION_KEYS:
                group.pop(key, None)
            if slots and all(
                torch.equal(slot[key], slots[0][key])
                for slot in slots[1:]
                for key in _CORRECTION_KEYS
            ):
                for key in _CORRECTION_KEYS:
                    group[key] = slots[0][key]
                    for slot in slots:
                        del slot[key]

    def _restore_adam_clocks(self) -> None:
        """Rebuild clock ownership from populated slots on the local partition."""
        individual = (
            self._multiple_tasks
            or bool(self._selected_rows)
            or any("bias_correction1" in slot for slot in self.state.values())
        )
        has_group_clock = any("bias_correction1" in g for g in self.param_groups)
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
            if "bias_correction1" not in group:
                continue
            corrections = tuple(group.pop(key) for key in _CORRECTION_KEYS)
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
            self._adam_signature = adam_signature or None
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
            for name in ("exp_avg", "exp_avg_sq"):
                state[name] = state[name].to(p.device).contiguous()
            owner = state if self._per_parameter_adam_clock else group
            for clock, name in zip(corrections, _CORRECTION_KEYS, strict=True):
                if name not in owner:
                    owner[name] = torch.zeros((), dtype=torch.float32, device=p.device)
                clock.append(owner[name])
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

    def _adam_rows(
        self,
        active: MuonGroup,
        param: torch.Tensor,
        rows: tuple[int, ...],
        decay: bool,
        clocks: list[torch.Tensor],
    ) -> None:
        """Bind selected Adam rows to independent moment and correction views."""
        state = self.state[param]
        if not state:
            for name in ("exp_avg", "exp_avg_sq"):
                state[name] = torch.zeros_like(param, dtype=torch.float32)
            for name in (*_CORRECTION_KEYS, "step"):
                state[name] = param.new_zeros(len(param), dtype=torch.float32)
        for row in rows:
            value = param[row]
            value.grad = param.grad[row]
            active.adam.append(value)
            if decay:
                active.decay.append(value)
            clocks.append(state["step"][row])
            active.averages.append(state["exp_avg"][row])
            active.squares.append(state["exp_avg_sq"][row])
            for values, name in zip(active.corrections, _CORRECTION_KEYS, strict=True):
                values.append(state[name][row])

    def _update_banks(self, index: int, clip: torch.Tensor | None) -> None:
        """Bind the active rows and reuse the dense tensor update equations."""
        group = self.param_groups[index]
        active = MuonGroup(group, [], [], [], [], ([], []), [], 0)
        partial = {}
        clocks = []
        for param, role, shape in self._routing[index].banks:
            rows = self._selected_rows[param]
            if param.grad is None or not rows:
                continue
            if shape is None:
                self._adam_rows(active, param, rows, role == "adamw", clocks)
                continue
            entry = self._active_matrix(param, shape, group)
            if len(rows) == len(param):
                active.muon.append(entry)
            elif entry.batch_size < len(param):
                # A single logical matrix spans the selected and absent rows.
                # Gather only active values, gradients and momentum. Only the
                # Newton-Schulz iteration needs the full matrix dimensions.
                partial[len(active.muon)] = (entry, rows)
                value = torch.stack([param[r] for r in rows])
                value.grad = torch.stack([param.grad[r] for r in rows])
                momentum = torch.stack([entry.momentum[r] for r in rows])
                active.muon.append(replace(entry, param=value, momentum=momentum))
            else:
                # Independent slices are direct views, including the score.
                slices = entry.batch_size // len(param)
                for row in rows:
                    value = param[row]
                    value.grad = param.grad[row]
                    score = None
                    if entry.score is not None:
                        score = entry.score.view(len(param), slices)[row]
                    active.muon.append(
                        replace(
                            entry,
                            param=value,
                            momentum=entry.momentum[row],
                            score=score,
                            batch_size=slices,
                        )
                    )
        if clocks:
            torch._foreach_add_(clocks, 1.0)
        self._reference_step(active, clip, partial)
        for i, (entry, rows) in partial.items():
            updated = active.muon[i]
            torch._foreach_copy_(
                [entry.param[r] for r in rows], list(updated.param.unbind())
            )
            torch._foreach_copy_(
                [entry.momentum[r] for r in rows], list(updated.momentum.unbind())
            )

    def _reference_step(
        self,
        active: MuonGroup,
        clip: torch.Tensor | None,
        partial: dict[int, tuple[MuonMatrix, tuple[int, ...]]] | None = None,
    ) -> None:
        """Apply the PyTorch update for tensors without a dense CUDA layout."""
        if not active.adam and not active.muon:
            return
        group = active.group
        lr, decay = group["lr_device"], group["weight_decay"]

        def gradient(p: torch.Tensor) -> torch.Tensor:
            if clip is None:
                return p.grad
            if p.grad.dtype in (torch.float16, torch.bfloat16):
                return (p.grad.float() * clip).to(p.dtype)
            return p.grad * clip

        if active.adam:
            if decay > 0 and active.decay:
                self._weight_decay_inplace(
                    active.decay, 1.0 - lr * (active.adam_factor * decay)
                )
            self._advance_clocks(active)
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
        updates = _compute_muon_nesterov_updates(grads, buffers, group["momentum"])
        if partial:
            for i, (entry, rows) in partial.items():
                full = torch.zeros_like(entry.param)
                torch._foreach_copy_([full[r] for r in rows], list(updates[i].unbind()))
                updates[i] = full
        matrices = [
            u.reshape(entry.batch_size, entry.rows, entry.cols)
            for u, entry in zip(updates, active.muon, strict=True)
        ]
        buckets: dict[tuple[Any, ...], list[int]] = {}
        for i, entry in enumerate(active.muon):
            key = (entry.rows, entry.cols, params[i].device, params[i].dtype)
            buckets.setdefault(key, []).append(i)
        for indices in buckets.values():
            batch = [matrices[i] for i in indices]
            x = batch[0] if len(batch) == 1 else torch.cat(batch)
            if active.muon[indices[0]].gram:
                y = self._kernels.gram(x)
            else:
                y = self._kernels.standard(x, allow_flash=not group["enable_gram"])
            pos = 0
            for i in indices:
                p, entry = params[i], active.muon[i]
                end = pos + entry.batch_size
                delta = y[pos:end]
                if partial and i in partial:
                    original, rows = partial[i]
                    matrix = delta.reshape_as(original.param)
                    delta = torch.stack([matrix[r] for r in rows]).view(
                        1, -1, entry.cols
                    )
                delta = delta * entry.scale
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
            if (self._selected_rows or not ready) and bool(skip):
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
        if self._selected_rows:
            for index in range(len(self.param_groups)):
                self._update_banks(index, clip)
        if not signature:
            return loss
        if cuda is not None:
            cuda.step(
                signature,
                self._parameters,
                grads,
                self.param_groups,
                self._active_group,
                self._advance_clocks,
                clip,
                skip,
            )
        else:
            for index in range(len(self.param_groups)):
                self._reference_step(self._active_group(index), clip)
        return loss
