# SPDX-License-Identifier: LGPL-3.0-or-later
"""Regression tests for shared argcheck optimizer defaults on the JAX backend."""

from __future__ import (
    annotations,
)

import pytest

from deepmd.jax.env import (
    jax,
    jnp,
    nnx,
)
from deepmd.jax.optimizer import (
    build_optimizer,
    update_optimizer,
)
from deepmd.utils.argcheck import (
    optimizer_args,
)


class _DummyModel(nnx.Module):
    def __init__(self) -> None:
        self.weight = nnx.Param(jnp.array([[1.0, -0.5], [0.25, 2.0]]))
        self.bias = nnx.Param(jnp.array([0.1, -0.2]))

    def adam_route_patterns(self) -> list[str]:
        return ["bias"]


def _normalized_optimizer(optimizer_type: str, **overrides) -> dict:
    raw = {"type": optimizer_type, **overrides}
    return optimizer_args().normalize_value(raw, trim_pattern="_*")


@pytest.mark.parametrize("optimizer_type", ["Adam", "AdamW", "HybridMuon"])
def test_normalized_optimizer_defaults_step_cleanly_on_jax(
    optimizer_type: str,
) -> None:
    """Normalized optimizer configs containing pt_expt defaults run on JAX."""
    models = {"Default": _DummyModel()}
    cfg = _normalized_optimizer(optimizer_type)
    tx = build_optimizer(models, cfg)
    optimizer = nnx.Optimizer(models, tx, wrt=nnx.Param)

    def loss_fn(m: dict[str, _DummyModel]) -> jax.Array:
        return jnp.sum(m["Default"].weight ** 2) + jnp.sum(m["Default"].bias ** 2)

    grads = nnx.grad(loss_fn)(models)
    before = jnp.array(models["Default"].weight[...])
    update_optimizer(optimizer, models, grads, learning_rate=1e-2)
    after = jnp.array(models["Default"].weight[...])
    assert not jnp.allclose(before, after)


@pytest.mark.parametrize("optimizer_type", ["Adam", "AdamW", "HybridMuon"])
@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("long_range_kernel_lr_scale", 0.5),
        ("long_range_kernel_train_start_step", 10),
        ("long_range_kernel_amp_floor", 0.01),
    ],
)
def test_non_default_long_range_kernel_options_are_rejected_on_jax(
    optimizer_type: str, key: str, value: float
) -> None:
    """Explicit pt_expt-only long-range kernel options raise on JAX."""
    models = {"Default": _DummyModel()}
    cfg = _normalized_optimizer(optimizer_type, **{key: value})
    with pytest.raises(ValueError, match="pt_expt only"):
        build_optimizer(models, cfg)
