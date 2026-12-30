# SPDX-License-Identifier: LGPL-3.0-or-later
"""Vacuum reference caching in eager and traced execution."""

import pytest
import torch
from torch.fx.experimental.proxy_tensor import (
    make_fx,
)

from deepmd.execution.bindings.vacuum import (
    fused_atom_bias,
)

from ..support.vacuum_reference import (
    reference_model,
)


def test_eager_reference_tracks_model_weights(monkeypatch: pytest.MonkeyPatch) -> None:
    """A repeated no-grad call reuses the reference until a model tensor changes."""
    model = reference_model(monkeypatch)
    atomic = model.atomic_model
    fitting = atomic.fitting_net
    names = tuple(model.state_dict())

    def fail() -> None:
        raise AssertionError("a static reference must not be rebuilt")

    with torch.no_grad():
        initial = fused_atom_bias(atomic, atomic)
        with monkeypatch.context() as patch:
            patch.setattr(atomic.descriptor, "serialize", fail)
            torch.testing.assert_close(fused_atom_bias(atomic, atomic), initial)
        traced = make_fx(
            lambda: fused_atom_bias(atomic, atomic),
            tracing_mode="fake",
            _allow_non_fake_inputs=True,
        )()
        next(fitting.parameters()).add_(0.25)
        current = fused_atom_bias(atomic, atomic)
        assert not torch.equal(current, initial)
        assert tuple(model.state_dict()) == names

    # The reference remains part of the gradient graph after eager evaluation.
    bias = fused_atom_bias(atomic, atomic)
    torch.testing.assert_close(traced(), bias, rtol=0, atol=0)
    gradients = torch.autograd.grad(bias.sum(), tuple(fitting.parameters()))
    assert any(torch.count_nonzero(gradient) for gradient in gradients)
