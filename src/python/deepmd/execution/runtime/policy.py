# SPDX-License-Identifier: LGPL-3.0-or-later
"""Validation settings and inference defaults for model construction."""

import os
from collections.abc import (
    Iterator,
    Mapping,
)
from contextlib import (
    contextmanager,
)
from contextvars import (
    ContextVar,
)
from typing import (
    Any,
    NamedTuple,
)

_TF32_INFER_PRECISIONS = {"0": "highest", "1": "high", "2": "medium"}
BOOL_ENV_VALUES = {
    "1": True,
    "true": True,
    "yes": True,
    "on": True,
    "0": False,
    "false": False,
    "no": False,
    "off": False,
}


class ValidationPolicy(NamedTuple):
    """Settings shared by the trainer and the descriptors it constructs."""

    compiled_infer: bool
    matmul_precision: str
    amp_infer: bool

    @classmethod
    def from_config(
        cls, params: Mapping[str, Any], *, enable_compile: bool
    ) -> "ValidationPolicy":
        """Resolve validation compilation and precision before constructing the model."""
        return cls(
            compiled_infer=enable_compile and params.get("compiled_infer", False),
            matmul_precision=infer_matmul_precision(
                default=params.get("tf32_infer", False)
            ),
            amp_infer=infer_amp_enabled(
                os.environ.get("DP_AMP_INFER", "1" if params.get("amp_infer") else "0")
            ),
        )


_validation: ContextVar[ValidationPolicy | None] = ContextVar(
    "validation_policy", default=None
)


def infer_matmul_precision(*, default: bool = False) -> str:
    """Resolve FP32 matmul precision, giving ``DP_TF32_INFER`` precedence."""
    value = os.environ.get("DP_TF32_INFER", "1" if default else "0").strip()
    if value not in _TF32_INFER_PRECISIONS:
        raise ValueError(f"DP_TF32_INFER must be one of 0/1/2, got {value!r}")
    return _TF32_INFER_PRECISIONS[value]


def parse_boolean(name: str, raw: str) -> bool:
    """Parse a runtime or deployment setting with explicit Boolean aliases."""
    value = raw.strip().lower()
    if value not in BOOL_ENV_VALUES:
        choices = "/".join(BOOL_ENV_VALUES)
        raise ValueError(f"{name} must be one of {choices}, got {value!r}")
    return BOOL_ENV_VALUES[value]


def infer_activation_checkpointing() -> bool:
    """Allow evaluation-time recomputation only for eager descriptor calls."""
    enabled = parse_boolean("DP_ACT_INFER", os.environ.get("DP_ACT_INFER", "0"))
    policy = _validation.get()
    return enabled and (policy is None or not policy.compiled_infer)


def infer_amp_enabled(value: str | None = None) -> bool:
    """Resolve an explicit trace setting or the descriptor's evaluation mode."""
    if value is None:
        policy = _validation.get()
        if policy is not None:
            return policy.amp_infer
        value = os.environ.get("DP_AMP_INFER", "0")
    return parse_boolean("DP_AMP_INFER", value)


@contextmanager
def validation_policy(policy: ValidationPolicy | None) -> Iterator[None]:
    """Bind a trainer's settings or use independent prediction defaults."""
    token = _validation.set(policy)
    try:
        yield
    finally:
        _validation.reset(token)
