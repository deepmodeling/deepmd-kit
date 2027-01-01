# SPDX-License-Identifier: LGPL-3.0-or-later
"""Compare eager and compiled training on identical batches."""

from __future__ import (
    annotations,
)

from contextlib import (
    closing,
    contextmanager,
)
from copy import (
    deepcopy,
)
from typing import (
    TYPE_CHECKING,
)
from unittest.mock import (
    patch,
)

import torch

from deepmd.execution.compile.state import (
    slot_values,
    state_signature,
)
from deepmd.execution.geometry.frames import (
    forward_graph,
)
from deepmd.train.session.loop import (
    Trainer,
)
from deepmd.train.session.step import (
    apply_gradients,
)
from deepmd.train.session.workflow import (
    resolve_training,
)

if TYPE_CHECKING:
    from collections.abc import (
        Iterator,
    )

    from deepmd.train.session.tasks import (
        TrainingTask,
    )


_ENERGY_OUTPUTS = ("atom_energy", "energy", "force", "virial")
_TOL = {"atol": 1e-10, "rtol": 1e-10}


@contextmanager
def paired_trainers(
    script: dict,
) -> Iterator[tuple[Trainer, Trainer]]:
    """Run eager and compiled trainers on identical weights and task bindings."""
    config, bindings = resolve_training(script)
    with closing(Trainer(deepcopy(config), deepcopy(bindings))) as eager:
        config["training"]["enable_compile"] = True
        with closing(Trainer(config, bindings)) as compiled:
            compiled.wrapper.load_state_dict(eager.wrapper.state_dict())
            assert all(task.executor is None for task in eager.tasks.values())
            assert all(not task.executor._graphs for task in compiled.tasks.values())
            yield eager, compiled


@contextmanager
def expect_compiled_training(task: TrainingTask) -> Iterator[None]:
    """Observe the selected task only during its training objective."""
    executor = task.executor
    assert executor.model.training
    with patch.object(executor, "evaluate", wraps=executor.evaluate) as evaluate:
        yield
    evaluate.assert_called_once()
    assert any(key.training for key in executor._graphs)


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
    lr = eager.learning_rate

    def backward(trainer: Trainer) -> torch.Tensor:
        trainer.optimizer.zero_grad(set_to_none=True)
        loss, metrics, report, _ = trainer.wrapper(
            **inputs, cur_lr=lr, label=labels, task_key=task_key
        )
        assert report is None
        assert torch.isfinite(loss)
        assert all(not value.requires_grad for value in metrics.values())
        torch.testing.assert_close(metrics["rmse"], loss.detach().sqrt(), **_TOL)
        loss.backward()
        return loss.detach()

    loss_eager = backward(eager)
    with expect_compiled_training(compiled.tasks[task_key]):
        loss_compiled = backward(compiled)
    executor = compiled.tasks[task_key].executor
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
    task = eager.tasks[task_key]
    request = task.loss.required_outputs
    assert request == frozenset(outputs)
    assert_compiled_predictions_match(
        forward_graph(executor.model, **inputs, request=request, executor=executor),
        forward_graph(task.model, **inputs, request=request),
        outputs=outputs,
    )


def compare_training_step(
    compiled: Trainer,
    eager: Trainer,
    inputs: dict[str, torch.Tensor],
    labels: dict[str, torch.Tensor],
    *,
    task_key: str = "Default",
    outputs: tuple[str, ...] = _ENERGY_OUTPUTS,
) -> None:
    """Reuse one trace per state layout across batches and advance both models."""
    executor = compiled.tasks[task_key].executor
    cache = executor._graphs
    previous = dict(cache)
    state = state_signature(slot_values(executor._slots))
    assert_compiled_training_matches_eager(
        compiled, eager, inputs, labels, task_key=task_key, outputs=outputs
    )
    (current,) = (key for key in cache if key.state == state)
    assert cache.keys() == previous.keys() | {current}
    assert all(cache[key] is trace for key, trace in previous.items())
    assert {key.state for key in cache} <= {
        state_signature(slot_values(task.executor._slots))
        for task in compiled.tasks.values()
        if task.executor._graphs is cache
    }
    for trainer in (eager, compiled):
        assert apply_gradients(trainer)
    torch.testing.assert_close(
        dict(compiled.wrapper.named_parameters()),
        dict(eager.wrapper.named_parameters()),
        **_TOL,
    )
    torch.testing.assert_close(
        compiled.optimizer.state_dict(), eager.optimizer.state_dict(), **_TOL
    )
