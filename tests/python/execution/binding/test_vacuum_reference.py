# SPDX-License-Identifier: LGPL-3.0-or-later
"""Vacuum reference caching in eager and traced execution."""

import copy
from unittest.mock import (
    patch,
)

import pytest
import torch
from torch.fx.experimental.proxy_tensor import (
    make_fx,
)

from deepmd.dpmodel import (
    build,
)
from deepmd.execution.binding import (
    vacuum,
)
from deepmd.execution.runtime.target import (
    kernel_target,
)
from tests.cases.compositions.vacuum_reference import (
    CONFIG,
    PRESET,
)
from tests.support.execution.dpa4_kernels import (
    disable_kernel_levels,
)


def reference_model(monkeypatch: pytest.MonkeyPatch) -> torch.nn.Module:
    disable_kernel_levels(monkeypatch)
    config = copy.deepcopy(CONFIG)
    config["descriptor"].update(precision="float32")
    config["fitting_net"].update(
        precision="float32", vacuum_ref=True, numb_fparam=0, numb_aparam=0
    )
    config["preset_out_bias"] = PRESET
    with kernel_target(torch.device("cpu")):
        return build(config).eval()


def test_eager_reference_tracks_model_weights(monkeypatch: pytest.MonkeyPatch) -> None:
    """A repeated no-grad call reuses the reference until a model tensor changes."""
    model = reference_model(monkeypatch)
    atomic = model.atomic_model
    fitting = atomic.fitting_net
    names = tuple(model.state_dict())

    with (
        torch.no_grad(),
        patch.object(
            vacuum, "static_vacuum_bias", wraps=vacuum.static_vacuum_bias
        ) as build,
    ):
        initial = vacuum.fused_atom_bias(atomic, atomic)
        build.assert_called_once_with(atomic)
        torch.testing.assert_close(vacuum.fused_atom_bias(atomic, atomic), initial)
        build.assert_called_once()
        traced = make_fx(
            lambda: vacuum.fused_atom_bias(atomic, atomic),
            tracing_mode="fake",
            _allow_non_fake_inputs=True,
        )()
        build.assert_called_once()
        fitting.nets[()].output_layer.w.add_(0.25)
        current = vacuum.fused_atom_bias(atomic, atomic)
        assert build.call_count == 2
        assert not torch.equal(current, initial)
        assert tuple(model.state_dict()) == names

    # The reference remains part of the gradient graph after eager evaluation.
    bias = vacuum.fused_atom_bias(atomic, atomic)
    torch.testing.assert_close(traced(), bias, rtol=0, atol=0)
    gradients = torch.autograd.grad(bias.sum(), tuple(fitting.parameters()))
    assert any(torch.count_nonzero(gradient) for gradient in gradients)
