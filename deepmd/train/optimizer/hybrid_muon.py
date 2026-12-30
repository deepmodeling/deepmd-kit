# SPDX-License-Identifier: LGPL-3.0-or-later
"""
HybridMuon optimizer for PyTorch models.

Each module declares the parameters that require Adam or AdamW. Shared
parameters inherit the declarations of all their owners. The remaining
parameters use their effective shape and the configured ``muon_mode``.

- Unmarked parameters of effective rank below two use Adam without decay.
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
Explicit AdamW routes apply decoupled weight decay regardless of rank.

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
from torch.optim.optimizer import (
    Optimizer,
)

from deepmd.train.triton_runtime import (
    TRITON_AVAILABLE,
    dense_cuda,
    device_table,
)

from .magma import (
    damping,
)
from .newton_schulz import (
    FLASH_MIN_DIM,
    _batched_newton_schulz_orth,
    _flash_newton_schulz_orth,
    _GramNewtonSchulzOrthogonalizer,
    flash_iteration,
    standard_iteration,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterable,
        Sequence,
    )

    from .hybrid_muon_cuda import (
        AdamBatch,
        MuonBatch,
    )

DYNAMO_CACHE_SIZE_LIMIT = 64
_dynamo_config.cache_size_limit = max(
    int(_dynamo_config.cache_size_limit),
    DYNAMO_CACHE_SIZE_LIMIT,
)


ADAM_EPS = 1e-20
CUDA_GRAPH_WARMUP_STEPS = 2
_GradientSignature = tuple[int, ...]


@dataclass(slots=True)
class _ActiveGroup:
    """Live parameter routes and optimizer clocks for one gradient signature."""

    group: dict[str, Any]
    adam: list[torch.Tensor]
    decay: list[torch.Tensor]
    muon: list[dict[str, Any]]
    corrections: tuple[list[torch.Tensor], list[torch.Tensor]]
    adam_batch: AdamBatch | None = None
    muon_batches: tuple[MuonBatch, ...] = ()

    @property
    def adam_factor(self) -> float:
        adjust = self.group["lr_adjust"]
        return 1.0 if adjust <= 0 else 1.0 / adjust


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


class HybridMuonOptimizer(Optimizer):
    """
    Combine Muon matrix updates with Adam and AdamW.

    Bind the owning modules' roles with :meth:`bind_parameters` before
    restoring optimizer state or taking a step. Without a binding, the
    effective shape alone selects the update.

    Update Rules
    ------------
    Muon (>=2D params):
        1. Momentum update: m_t = beta*m_{t-1} + (1-beta)*g_t
        2. Nesterov lookahead: update = beta*m_t + (1-beta)*g_t
        3. Newton-Schulz orthogonalization: orth = NS(update)
        4. Scaling: scale = coeff*sqrt(max(m,n)) or sqrt(max(1, m/n))
        5. Parameter update: theta -= lr * scale * orth

    Adam:
        Standard Adam with bias correction and float32 moments.
        The AdamW group also applies decoupled weight decay.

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
    enable_gram : bool
        Use Gram Newton-Schulz for rectangular matrices and the standard
        iteration for square matrices. Default is True.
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
        Damping leaves Adam and AdamW updates unchanged.
    use_cuda_graph : bool
        Capture and replay the matrix iteration on CUDA after warmup.

    Examples
    --------
    >>> optimizer = HybridMuonOptimizer(model.parameters(), lr=5e-4)
    >>> optimizer.bind_parameters(model.parameters(), parameter_roles(model))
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
        enable_gram: bool = True,
        flash_muon: bool = True,
        magma_muon: bool = True,
        use_foreach: bool | None = None,
        use_cuda_graph: bool = True,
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
        }
        super().__init__(params, defaults)

        # === Step 3. Parameter ownership ===
        self._multiple_tasks = False
        self._roles: dict[torch.Tensor, str] | None = None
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

        # Captured iterations consume a fixed wide workspace. A signature
        # selects the active heads without taking ownership of live gradients.
        self._graph_enabled = use_cuda_graph
        self._graphs: dict[_GradientSignature, torch.cuda.CUDAGraph] = {}
        self._plans: dict[_GradientSignature, list[_ActiveGroup]] = {}
        self._workspaces: dict[int, torch.Tensor] = {}
        self._plan_key: tuple[Any, ...] = ()
        self._next_grad_scale: torch.Tensor | None = None
        self._skip_update: torch.Tensor | None = None
        self._graph_warmups: dict[_GradientSignature, int] = {}
        self._graph_params: tuple[torch.Tensor, ...] = ()
        self._graph_pool: Any | None = None
        self._graph_capture_stream: torch.cuda.Stream | None = None
        self._adam_ones: dict[torch.device, torch.Tensor] = {}
        self._adam_param_indices: frozenset[int] = frozenset()
        self._adam_signature: _GradientSignature | None = None
        self._per_parameter_adam_clock = False
        self._bias_corrections_migrated = False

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
        self._routing_built = False

    def _route(
        self, parameter: torch.Tensor, mode: str
    ) -> tuple[str, tuple[int, int, int] | None]:
        """Resolve the update and optional matrix view for one live parameter."""
        role = _shape_role(parameter) if self._roles is None else self._roles[parameter]
        if role != "muon":
            return role, None
        matrix = get_matrix_view_shape(get_effective_shape(parameter.shape), mode)
        return ("muon", matrix) if matrix is not None else ("adamw", None)

    def validate_moments(
        self, groups: Sequence[dict[str, Any]], checkpoint: dict[str, Any]
    ) -> None:
        """Match each recorded slot to its owner's update before loading."""
        state = checkpoint["state"]
        for live, saved in zip(groups, checkpoint["param_groups"], strict=True):
            if "muon_mode" not in saved:
                raise ValueError("Expected a HybridMuon optimizer checkpoint")
            for parameter, slot in zip(live["params"], saved["params"], strict=True):
                if slot in state:
                    _, matrix = self._route(parameter, saved["muon_mode"])
                    _check_moments(state[slot], slot, matrix)

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """
        Load optimizer state and invalidate captured runtime state.

        Parameters
        ----------
        state_dict : dict[str, Any]
            Optimizer state returned by :meth:`state_dict`.
        """
        self.validate_moments(self.param_groups, state_dict)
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
                            f"HybridMuon {name} shape {value.shape} differs from parameter shape {p.shape}"
                        )
                    source = state_dict["state"][key][name]
                    dtype = p.dtype if name == "momentum_buffer" else torch.float32
                    # Same-device loads can retain the caller's live state tensor.
                    if value is source or value.dtype != dtype:
                        value = source.to(device=p.device, dtype=dtype, copy=True)
                    self.state[p][name] = value.contiguous()
        self._routing_built = False
        self._adam_signature = None
        self._per_parameter_adam_clock = False
        self._bias_corrections_migrated = False
        self._next_grad_scale = None
        self._skip_update = None
        self._clear_cuda_graphs()

    def _clear_cuda_graphs(self) -> None:
        """Discard captures whose tensor addresses or routing may be stale."""
        self._graphs.clear()
        self._graph_warmups.clear()
        self._ns_buffers.clear()
        self._plans.clear()
        self._workspaces.clear()
        self._plan_key = ()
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
        Lazily initialize the Gram orthogonalizer.

        Returns
        -------
        _GramNewtonSchulzOrthogonalizer
            Shared Gram orthogonalizer instance for the optimizer.
        """
        if self._gram_orthogonalizer is None:
            self._gram_orthogonalizer = _GramNewtonSchulzOrthogonalizer()
        return self._gram_orthogonalizer

    def _build_param_routing(self) -> None:
        """Group live parameters in slot order once per binding."""
        if self._routing_built:
            return

        self._clear_cuda_graphs()
        self._routing = []
        parameters = []
        adam_indices = []
        for group in self.param_groups:
            muon_params = []
            adam_no_decay = []
            adam_decay = []
            for p in group["params"]:
                if not p.numel():
                    continue
                role, matrix = self._route(p, group["muon_mode"])
                if matrix is None:
                    adam_indices.append(len(parameters))
                    target = adam_no_decay if role == "adam" else adam_decay
                    target.append(p)
                else:
                    batch_size, rows, cols = matrix
                    muon_params.append(
                        {
                            "param": p,
                            "batch_size": batch_size,
                            "rows": rows,
                            "cols": cols,
                        }
                    )
                parameters.append(p)
            self._routing.append(
                {
                    "muon_params": muon_params,
                    "adam_no_decay": adam_no_decay,
                    "adam_decay": adam_decay,
                }
            )

        self._graph_params = tuple(parameters)
        self._adam_param_indices = frozenset(adam_indices)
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

        if self._per_parameter_adam_clock:
            return
        for key in ("beta1_pow_device", "beta2_pow_device"):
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

        # Every partition of a multi-task model uses local clocks from
        # the first step, even if only a different rank owns a private head.
        if has_per_parameter_clock or self._multiple_tasks:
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
            if not group["params"]:
                continue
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

    def _active_group(self, index: int) -> _ActiveGroup:
        """Bind the current owners and initialize only their checkpoint state."""
        group = self.param_groups[index]
        route = self._routing[index]
        adam, decay = [], []
        corrections: tuple[list[torch.Tensor], list[torch.Tensor]] = ([], [])
        for key in ("adam_no_decay", "adam_decay"):
            for p in route[key]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if "exp_avg" not in state:
                    state["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                    state["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)
                    if self._per_parameter_adam_clock:
                        for name in ("bias_correction1", "bias_correction2"):
                            state[name] = torch.zeros(
                                (), dtype=torch.float32, device=p.device
                            )
                for name in ("exp_avg", "exp_avg_sq"):
                    state[name] = state[name].to(p.device).contiguous()
                if self._per_parameter_adam_clock:
                    for clock, name in zip(
                        corrections,
                        ("bias_correction1", "bias_correction2"),
                        strict=True,
                    ):
                        state[name] = state[name].to(p.device)
                        clock.append(state[name])
                adam.append(p)
                if key == "adam_decay":
                    decay.append(p)
        muon = []
        for entry in route["muon_params"]:
            p = entry["param"]
            if p.grad is None:
                continue
            state = self.state[p]
            if "momentum_buffer" not in state:
                state["momentum_buffer"] = torch.zeros_like(
                    p, memory_format=torch.contiguous_format
                )
            else:
                state["momentum_buffer"] = state["momentum_buffer"].to(p).contiguous()
            if group["magma_muon"]:
                score = state.get("magma_score")
                shape = (entry["batch_size"],)
                if score is None or score.shape != shape:
                    score = p.new_full(shape, 0.5, dtype=torch.float32)
                state["magma_score"] = score.to(dtype=torch.float32, device=p.device)
            rows, cols = entry["rows"], entry["cols"]
            scale = (
                group["lr_adjust_coeff"] * math.sqrt(max(rows, cols))
                if group["lr_adjust"] <= 0
                else math.sqrt(max(1.0, rows / cols))
            )
            muon.append(dict(entry, scale=scale))
        return _ActiveGroup(group, adam, decay, muon, corrections)

    def _advance_individual_clocks(
        self, active: _ActiveGroup, skip: torch.Tensor | None = None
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

    def _reference_step(self, active: _ActiveGroup, clip: torch.Tensor | None) -> None:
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
            avg = [self.state[p]["exp_avg"] for p in active.adam]
            sq = [self.state[p]["exp_avg_sq"] for p in active.adam]
            grads = [gradient(p).float() for p in active.adam]
            self._adam_update_moments(avg, sq, grads, *group["adam_betas"])
            self._adam_apply_updates(
                active.adam, avg, sq, *active.corrections, group, active.adam_factor
            )
        if not active.muon:
            return
        params = [entry["param"] for entry in active.muon]
        if decay > 0:
            self._weight_decay_inplace(params, 1.0 - lr * decay)
        buffers = [self.state[p]["momentum_buffer"] for p in params]
        grads = [
            gradient(p).to(buf.dtype) for p, buf in zip(params, buffers, strict=True)
        ]
        updates = _compute_muon_nesterov_updates(
            grads, buffers, group["momentum"], self._use_foreach
        )
        buckets: dict[tuple[int, int, torch.device, torch.dtype], list[int]] = {}
        for i, entry in enumerate(active.muon):
            key = entry["rows"], entry["cols"], params[i].device, params[i].dtype
            buckets.setdefault(key, []).append(i)
        for (rows, cols, device, _), indices in buckets.items():
            matrices = [updates[i].reshape(-1, rows, cols) for i in indices]
            x = matrices[0] if len(matrices) == 1 else torch.cat(matrices)
            if group["enable_gram"] and rows != cols:
                y = self._get_gram_orthogonalizer()(x)
            elif self._flash_enabled(x, group):
                y = _flash_newton_schulz_orth(
                    x[0], *self._get_ns_buffers(min(rows, cols), device)
                ).unsqueeze(0)
            else:
                y = _batched_newton_schulz_orth(x)
            pos = 0
            for i in indices:
                p, entry = params[i], active.muon[i]
                end = pos + entry["batch_size"]
                delta = y[pos:end] * entry["scale"]
                if group["magma_muon"]:
                    factor = damping(buffers[i], grads[i], self.state[p]["magma_score"])
                    delta = delta * factor.to(delta.dtype).view(-1, 1, 1)
                p.add_((delta.reshape_as(p) * lr).to(p.dtype), alpha=-1)
                pos = end

    def _flash_enabled(self, x: torch.Tensor, group: dict[str, Any]) -> bool:
        return (
            self._use_flash
            and x.is_cuda
            and dense_cuda(x, x.device)
            and not group["enable_gram"]
            and x.shape[0] == 1
            and min(x.shape[-2:]) >= FLASH_MIN_DIM
        )

    def _cuda_plan(self, signature: _GradientSignature) -> list[_ActiveGroup]:
        """Build immutable address tables for one active set on the guarded device."""
        from .hybrid_muon_cuda import (
            AdamBatch,
            MuonBatch,
        )

        indices = {id(self._graph_params[k]): i for i, k in enumerate(signature)}
        groups = []
        for index, group in enumerate(self.param_groups):
            active = self._active_group(index)
            groups.append(active)
            if active.adam:
                active.adam_batch = AdamBatch(
                    active.adam, self.state, indices, {id(p) for p in active.decay}
                )
            if not active.muon:
                continue
            # Mutually exclusive task signatures reuse the same storage.
            if index not in self._workspaces:
                count = sum(
                    e["param"].numel() for e in self._routing[index]["muon_params"]
                )
                self._workspaces[index] = torch.empty(
                    count, dtype=torch.float32, device=group["lr_device"].device
                )
            workspace = self._workspaces[index]
            batches = []
            for gram in (True, False):
                entries = [
                    e
                    for e in active.muon
                    if (group["enable_gram"] and e["rows"] != e["cols"]) == gram
                ]
                if entries:
                    batch = MuonBatch(
                        entries,
                        self.state,
                        indices,
                        workspace,
                        gram,
                        group["magma_muon"],
                    )
                    batches.append(batch)
                    workspace = workspace[batch.updates.numel() :]
            active.muon_batches = tuple(batches)
        return groups

    def _finish_muon(
        self, groups: list[_ActiveGroup], skip: torch.Tensor | None
    ) -> None:
        for active in groups:

            def standard(x: torch.Tensor, out: torch.Tensor) -> None:
                if self._flash_enabled(x, active.group):
                    buffers = self._get_ns_buffers(x.shape[1], x.device)
                    out[0].copy_(flash_iteration(x[0], *buffers))
                else:
                    standard_iteration(x, out)

            for batch in active.muon_batches:
                batch.apply(
                    active.group["lr_device"],
                    active.group["weight_decay"],
                    self._get_gram_orthogonalizer(),
                    standard,
                    skip,
                )

    def _cuda_step(
        self,
        signature: _GradientSignature,
        grads: tuple[torch.Tensor, ...],
        clip: torch.Tensor | None,
        skip: torch.Tensor | None,
    ) -> None:
        device = grads[0].device
        # ZeRO may replace bucket storage. Captured update constants also
        # belong to the plan, while the scheduled learning rate stays live.
        key = (
            device,
            grads[0].dtype,
            skip.data_ptr() if skip is not None else None,
            tuple(p.data_ptr() for p in self._graph_params),
            tuple(
                (
                    g["weight_decay"],
                    g["lr_adjust"],
                    g["lr_adjust_coeff"],
                    g["enable_gram"],
                    g["magma_muon"],
                )
                for g in self.param_groups
            ),
        )
        if key != self._plan_key:
            self._clear_cuda_graphs()
            self._plan_key = key
        if signature not in self._plans:
            self._plans[signature] = self._cuda_plan(signature)
        groups = self._plans[signature]
        pointers = device_table([g.data_ptr() for g in grads], device)
        for active in groups:
            group = active.group
            if active.adam_batch is not None:
                self._advance_individual_clocks(active, skip)
                active.adam_batch.apply(
                    group,
                    pointers,
                    clip,
                    active.adam_factor,
                    ADAM_EPS,
                    self._per_parameter_adam_clock,
                    skip,
                )
            for batch in active.muon_batches:
                batch.prepare(pointers, clip, group["momentum"], skip)
        torch.autograd.graph.increment_version(
            [self._graph_params[i] for i in signature]
        )
        if not any(g.muon_batches for g in groups):
            return
        if not self._graph_enabled:
            self._finish_muon(groups, skip)
            return
        if signature not in self._graphs:
            warmups = self._graph_warmups.get(signature, 0)
            if warmups < CUDA_GRAPH_WARMUP_STEPS:
                self._graph_warmups[signature] = warmups + 1
                self._finish_muon(groups, skip)
                return
            if self._graph_pool is None:
                self._graph_pool = torch.cuda.graph_pool_handle()
                self._graph_capture_stream = torch.cuda.Stream(device=device)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(
                graph,
                pool=self._graph_pool,
                stream=self._graph_capture_stream,
                capture_error_mode="thread_local",
            ):
                self._finish_muon(groups, skip)
            self._graphs[signature] = graph
            self._graph_warmups.pop(signature)
        self._graphs[signature].replay()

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
        fused = (
            TRITON_AVAILABLE
            and device is not None
            and device.type == "cuda"
            and all(
                dense_cuda(p, device) and p.dtype == grads[0].dtype
                for p in self._graph_params
            )
            and all(dense_cuda(g, device) and g.dtype == grads[0].dtype for g in grads)
        )
        # A cold signature may create state or change the Adam clock layout.
        # The decision stays local so every ZeRO rank still joins the broadcast.
        if (
            skip is not None
            and (not fused or signature not in self._plans)
            and bool(skip)
        ):
            return loss
        self._migrate_bias_corrections()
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
        assert device is not None
        if fused:
            with torch.cuda.device(device):
                self._cuda_step(signature, grads, clip, skip)
        else:
            for index in range(len(self.param_groups)):
                self._reference_step(self._active_group(index), clip)
        return loss
