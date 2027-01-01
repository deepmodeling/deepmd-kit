# SPDX-License-Identifier: LGPL-3.0-or-later
"""Tests for exponential moving-average model weights."""

import pytest
import torch

from deepmd.train.session.ema import (
    ModelEMA,
)


def test_update_groups_by_dtype(monkeypatch: pytest.MonkeyPatch) -> None:
    """Separate float32 and float64 updates into their own groups."""

    class MixedDtype(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fp32 = torch.nn.Parameter(torch.ones(3, dtype=torch.float32))
            self.fp64 = torch.nn.Parameter(torch.ones(2, dtype=torch.float64))

    model = MixedDtype()
    ema = ModelEMA(model, decay=0.875)
    assert len(ema._update_groups) == 2
    assert not ema._update_fallback
    dtypes = {params[0].dtype for _, params in ema._update_groups}
    assert dtypes == {torch.float32, torch.float64}

    with torch.no_grad():
        model.fp32.fill_(3.0)
        model.fp64.fill_(5.0)

    # Binding owns name traversal. An optimizer step only updates the groups.
    def reject_traversal(*args: object) -> None:
        pytest.fail("EMA update traversed the model parameters")

    monkeypatch.setattr(ModelEMA, "_named_model_parameters", reject_traversal)
    ema.update()
    torch.testing.assert_close(
        ema.shadow_params["fp32"], torch.full_like(model.fp32, 1.25)
    )
    torch.testing.assert_close(
        ema.shadow_params["fp64"], torch.full_like(model.fp64, 1.5)
    )


@pytest.mark.parametrize("layout", ["transpose", "channels_last", "sliced"])
@pytest.mark.parametrize(
    "device",
    [
        pytest.param("cpu", marks=pytest.mark.cpu_ci),
        pytest.param(
            "cuda",
            marks=(
                pytest.mark.cuda_ci,
                pytest.mark.skipif(
                    not torch.cuda.is_available(), reason="CUDA unavailable"
                ),
            ),
        ),
    ],
)
def test_strided_layouts(layout: str, device: str) -> None:
    """Dense non-contiguous tensors stay grouped; gapped views stay isolated."""
    if layout == "transpose":
        value = torch.arange(12, device=device, dtype=torch.float32).reshape(3, 4).T
    elif layout == "channels_last":
        value = (
            torch.arange(120, device=device, dtype=torch.float32)
            .reshape(2, 3, 4, 5)
            .to(memory_format=torch.channels_last)
        )
    else:
        value = torch.arange(24, device=device, dtype=torch.float32).reshape(3, 8)[
            :, ::2
        ]
    model = torch.nn.Module()
    model.register_parameter("weight", torch.nn.Parameter(value))
    ema = ModelEMA(model, decay=0.5)
    assert bool(ema._update_fallback) == (layout == "sliced")
    assert bool(ema._update_groups) == (layout != "sliced")
    expected = ema.shadow_params["weight"].clone()
    for _ in range(3):
        with torch.no_grad():
            model.weight.add_(0.25)
            expected.lerp_(model.weight, 0.5)
        before = ema.shadow_params["weight"].clone()
        ema.update(torch.tensor(True, device=device))
        torch.testing.assert_close(ema.shadow_params["weight"], before, rtol=0, atol=0)
        ema.update(torch.tensor(False, device=device))
        torch.testing.assert_close(ema.shadow_params["weight"], expected)


@pytest.mark.parametrize("sparse_layout", ["coo", "csr"])
def test_sparse_parameters_rejected_at_bind(sparse_layout: str) -> None:
    """Unsupported layouts fail before any updates."""
    model = torch.nn.Linear(2, 2, bias=False)
    value = torch.ones(2, 2)
    value = value.to_sparse() if sparse_layout == "coo" else value.to_sparse_csr()
    model.weight = torch.nn.Parameter(value)
    match = f"weight.*torch.sparse_{sparse_layout}"
    with pytest.raises(ValueError, match=match):
        ModelEMA(model, decay=0.5)


def test_multitask_shared_parameters_and_checkpoint() -> None:
    """Shared inputs, checkpoint reload and shadow application preserve binding."""
    left = torch.nn.Linear(2, 2)
    right = torch.nn.Linear(2, 2)
    right.weight = left.weight
    models = {"right": right, "left": left}
    ema = ModelEMA(models, decay=0.5)
    expected = {name: tensor.clone() for name, tensor in ema.shadow_params.items()}
    for _ in range(3):
        with torch.no_grad():
            left.weight.add_(0.5)
            left.bias.add_(0.25)
            right.bias.sub_(0.25)
            for key, model in models.items():
                for name, param in model.named_parameters():
                    expected[f"{key}.{name}"].lerp_(param, 0.5)
        ema.update()
    for name in expected:
        torch.testing.assert_close(ema.shadow_params[name], expected[name])
    state = ema.state_dict()
    assert state["model"]["left.weight"] is state["model"]["right.weight"]
    for snapshot in (None, state):
        averaged = ema.averaged_state(torch.nn.ModuleDict(models), snapshot)
        assert averaged["left.weight"] is averaged["right.weight"]
        torch.testing.assert_close(averaged, expected)
    # Separate copies from an archive must still describe one shared tensor.
    state["model"]["right.weight"] = state["model"]["left.weight"].clone()
    ids = {name: id(tensor) for name, tensor in ema.shadow_params.items()}
    ema.update()
    ema.load_state_dict(state)
    assert ids == {name: id(tensor) for name, tensor in ema.shadow_params.items()}
    resumed = ModelEMA(models, decay=0.5, state=state)
    left.register_buffer("history", torch.zeros(1))
    view = ema.model_for_validation(torch.nn.ModuleDict(models))
    assert left.training and not view.training
    assert view["left"].weight is view["right"].weight
    assert view["left"].weight.is_set_to(ema.shadow_params["left.weight"])
    torch.testing.assert_close(view["right"].bias, expected["right.bias"])
    assert not torch.equal(left.weight, view["left"].weight)
    left.history = torch.ones(1)
    assert view["left"].history is left.history
    ema.update()
    torch.testing.assert_close(view["left"].weight, ema.shadow_params["left.weight"])
    resumed.update()
    for name in expected:
        torch.testing.assert_close(ema.shadow_params[name], resumed.shadow_params[name])

    state["model"]["right.weight"].add_(1.0)
    state["model"]["left.bias"].add_(1.0)
    with pytest.raises(ValueError, match="Conflicting EMA weights"):
        ema.load_state_dict(state)
    torch.testing.assert_close(
        ema.shadow_params["left.bias"], resumed.shadow_params["left.bias"]
    )


def test_singleton_strides_do_not_disable_foreach() -> None:
    """Size-one strides do not affect dense tensor traversal in foreach."""
    model = torch.nn.Module()
    model.weight = torch.nn.Parameter(
        torch.ones(2, 3).as_strided((2, 1, 3), (3, 123, 1))
    )
    ema = ModelEMA(model, decay=0.5)
    assert not ema._update_fallback
    with torch.no_grad():
        model.weight.fill_(5.0)
    ema.update()
    torch.testing.assert_close(ema.shadow_params["weight"], torch.full((2, 1, 3), 3.0))
