# SPDX-License-Identifier: LGPL-3.0-or-later
"""Version guard and eager comparisons for pt_expt ``torch.compile`` tests."""

from __future__ import (
    annotations,
)

import unittest
from typing import (
    TYPE_CHECKING,
)

import torch

from deepmd.pt_expt.execution.compat import (
    check_compile_torch_version,
)
from deepmd.pt_expt.execution.model import (
    forward_eager,
)

if TYPE_CHECKING:
    from deepmd.pt_expt.train.training import (
        Trainer,
    )

try:
    check_compile_torch_version()
except RuntimeError as error:
    _COMPILE_SUPPORT_ERROR = str(error)
else:
    _COMPILE_SUPPORT_ERROR = ""

REQUIRES_SUPPORTED_COMPILE = unittest.skipIf(
    bool(_COMPILE_SUPPORT_ERROR),
    _COMPILE_SUPPORT_ERROR,
)


def require_supported_compile() -> None:
    """Skip only those parameters of a test that invoke the compiler."""
    if _COMPILE_SUPPORT_ERROR:
        raise unittest.SkipTest(_COMPILE_SUPPORT_ERROR)


_ENERGY_OUTPUTS = ("atom_energy", "energy", "force", "virial")
_TOL = {"atol": 1e-10, "rtol": 1e-10}


def assert_compiled_predictions_match(
    compiled: dict[str, torch.Tensor],
    eager: dict[str, torch.Tensor],
    *,
    outputs: tuple[str, ...] = _ENERGY_OUTPUTS,
) -> None:
    """Check requested physical quantities independently of execution metadata."""
    for predictions in (compiled, eager):
        assert set(_ENERGY_OUTPUTS).intersection(predictions) == set(outputs)
    for key in outputs:
        torch.testing.assert_close(
            compiled[key], eager[key], **_TOL, msg=f"{key} mismatch"
        )


def assert_compiled_training_matches_eager(
    compiled: Trainer,
    eager: Trainer,
    inputs: dict[str, torch.Tensor],
    labels: dict[str, torch.Tensor],
    *,
    task_key: str = "Default",
    outputs: tuple[str, ...] = _ENERGY_OUTPUTS,
) -> None:
    """Compare the training objective, parameter gradients and physical predictions."""
    lr = eager.scheduler.get_last_lr()[0]

    def backward(trainer: Trainer) -> torch.Tensor:
        trainer.optimizer.zero_grad(set_to_none=True)
        loss, metrics, mask = trainer.wrapper(
            **inputs, cur_lr=lr, label=labels, task_key=task_key
        )
        assert mask is None
        assert torch.isfinite(loss)
        assert all(not value.requires_grad for value in metrics.values())
        torch.testing.assert_close(metrics["rmse"], loss.detach().sqrt(), **_TOL)
        loss.backward()
        return loss.detach()

    loss_eager = backward(eager)
    loss_compiled = backward(compiled)
    executor = compiled.wrapper.executors[task_key]
    assert executor._graphs
    torch.testing.assert_close(loss_compiled, loss_eager, **_TOL)

    def gradients(trainer: Trainer) -> dict[str, torch.Tensor | None]:
        return {name: param.grad for name, param in trainer.wrapper.named_parameters()}

    reference = gradients(eager)
    actual = gradients(compiled)
    assert list(actual) == list(reference)
    assert any(g is not None and g.any() for g in reference.values())
    torch.testing.assert_close(actual, reference, **_TOL)

    # Only the loss and detached diagnostics cross the training boundary.
    # Compare predictions before either optimizer changes the weights.
    request = eager.losses[task_key].required_outputs
    assert request == frozenset(outputs)
    assert_compiled_predictions_match(
        executor(**inputs, request=request),
        forward_eager(eager.models[task_key], **inputs, request=request),
        outputs=outputs,
    )
