# SPDX-License-Identifier: LGPL-3.0-or-later
from collections.abc import (
    Mapping,
)
from copy import (
    deepcopy,
)
from typing import (
    Any,
)

import optax
from jax.sharding import (
    NamedSharding,
)
from packaging.version import (
    Version,
)

from deepmd.dpmodel.train.schedule import (
    resolve_phys_muon_budget,
    resolve_phys_muon_start_step,
)
from deepmd.jax.common import (
    from_flat_state,
    to_flat_state,
)
from deepmd.jax.env import (
    flax_version,
    jax,
    nnx,
)

from .adam import (
    build_adam,
)
from .hybrid_muon import (
    build_hybrid_muon,
    export_hybrid_muon_state,
    import_hybrid_muon_state,
)
from .phys_muon import (
    build_phys_muon,
)


def build_optimizer(
    models: Mapping[str, Any],
    config: Mapping[str, Any],
    *,
    matrix_sharding: NamedSharding | None = None,
    num_steps: int = 0,
    lr_schedule: Any | None = None,
) -> optax.GradientTransformationExtraArgs:
    """Build the optimizer an input ``optimizer`` section configures.

    Parameters
    ----------
    models : Mapping[str, Any]
        Models of the training tasks; their ``adam_route_patterns`` select
        the HybridMuon / PhysMuon AdamW routes.
    config : Mapping[str, Any]
        The ``optimizer`` section, with ``type`` Adam, AdamW, HybridMuon, or PhysMuon.
    matrix_sharding : NamedSharding, optional
        Placement of the Muon orthogonalization batches.
    num_steps : int, optional
        Total training steps used to resolve ``start_ratio`` for PhysMuon when
        ``start_step`` is omitted.

    Returns
    -------
    optax.GradientTransformationExtraArgs
        Transformation taking the learning rate as an extra update argument.

    Raises
    ------
    ValueError
        If the type is unsupported or an option is unknown.
    """
    params = deepcopy(dict(config))
    optimizer_type = params.pop("type", "Adam")
    beta1 = params.pop("adam_beta1", 0.9)
    beta2 = params.pop(
        "adam_beta2", 0.95 if optimizer_type in ("HybridMuon", "PhysMuon") else 0.999
    )
    if optimizer_type in ("HybridMuon", "PhysMuon"):
        # The pure JAX implementation uses XLA for every matrix operation.
        params.pop("flash_muon", None)
        adam_patterns = sorted(
            {
                pattern
                for model in models.values()
                for pattern in model.adam_route_patterns()
            }
        )
        if optimizer_type == "HybridMuon":
            return build_hybrid_muon(
                adam_betas=(beta1, beta2),
                adam_patterns=adam_patterns,
                matrix_sharding=matrix_sharding,
                **params,
            )
        start_step = resolve_phys_muon_start_step(
            params, num_steps, lr_schedule=lr_schedule
        )
        params.pop("start_ratio", None)
        params.pop("start_lr", None)
        params.pop("start_step", None)
        budget_supported = (
            matrix_sharding is not None
            and matrix_sharding.num_devices >= 2
            and all(
                getattr(model, "uses_full_neighbor_list", lambda: True)()
                for model in models.values()
            )
        )
        params["budget"] = resolve_phys_muon_budget(
            params.get("budget", "auto"),
            supported=budget_supported,
        )
        return build_phys_muon(
            adam_betas=(beta1, beta2),
            adam_patterns=adam_patterns,
            matrix_sharding=matrix_sharding,
            start_step=start_step,
            **params,
        )
    if optimizer_type not in {"Adam", "AdamW"}:
        raise ValueError(f"Unsupported JAX optimizer type: {optimizer_type!r}")
    weight_decay = params.pop(
        "weight_decay", 0.001 if optimizer_type == "AdamW" else 0.0
    )
    epsilon = params.pop("adam_eps", 1e-8)
    if params:
        raise ValueError(f"Unknown {optimizer_type} options: {sorted(params)}")
    return build_adam(
        beta1=beta1,
        beta2=beta2,
        epsilon=epsilon,
        weight_decay=weight_decay,
        decoupled=optimizer_type == "AdamW",
    )


def update_optimizer(
    optimizer: nnx.Optimizer,
    model: Any,
    grads: Any,
    *,
    learning_rate: float | jax.Array,
    **kwargs: Any,
) -> None:
    """Apply gradients and Optax extra arguments across the NNX optimizer APIs.

    Flax 0.11 and later take the model at update time. Earlier optimizers own
    the model and do not forward extra arguments to their transformation.
    """
    if Version(flax_version) >= Version("0.11.0"):
        optimizer.update(model, grads, learning_rate=learning_rate, **kwargs)
        return

    from flax.nnx.training.optimizer import (
        _opt_state_variables_to_state,
        _update_opt_state,
    )

    params = nnx.state(optimizer.model, optimizer.wrt)
    # Older NNX differentiates a model dictionary into nested State objects,
    # whereas optimizer initialization stores one State with nested mappings.
    # Flattening and rebuilding preserves variable metadata and makes both
    # the gradient and activity trees match the parameter container structure.
    grads = from_flat_state(to_flat_state(nnx.State(grads)))
    active = kwargs.get("active")
    if active is not None:
        kwargs["active"] = from_flat_state(to_flat_state(nnx.State(active)))
    opt_state = _opt_state_variables_to_state(optimizer.opt_state)
    updates, new_opt_state = optimizer.tx.update(
        grads,
        opt_state,
        params,
        learning_rate=learning_rate,
        **kwargs,
    )
    new_params = optax.apply_updates(params, updates)
    optimizer.step.value += 1
    nnx.update(optimizer.model, new_params)
    _update_opt_state(optimizer.opt_state, new_opt_state)


__all__ = [
    "build_adam",
    "build_hybrid_muon",
    "build_optimizer",
    "build_phys_muon",
    "export_hybrid_muon_state",
    "import_hybrid_muon_state",
    "update_optimizer",
]
