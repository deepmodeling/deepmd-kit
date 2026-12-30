# SPDX-License-Identifier: LGPL-3.0-or-later
"""Tests for exponential moving-average model weights."""

import pytest
import torch

from deepmd.train.update.ema import (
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
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA unavailable"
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
        ema.update()
        torch.testing.assert_close(ema.shadow_params["weight"], expected)


@pytest.mark.parametrize("sparse_layout", ["coo", "csr"])
def test_sparse_parameters_rejected_at_bind(sparse_layout: str) -> None:
    """Unsupported layouts fail clearly at construction and atomic rebind."""
    first = torch.nn.Linear(2, 2, bias=False)
    ema = ModelEMA(first, decay=0.5)
    second = torch.nn.Linear(2, 2, bias=False)
    value = torch.ones(2, 2)
    value = value.to_sparse() if sparse_layout == "coo" else value.to_sparse_csr()
    second.weight = torch.nn.Parameter(value)
    match = f"weight.*torch.sparse_{sparse_layout}"
    with pytest.raises(ValueError, match=match):
        ModelEMA(second, decay=0.5)
    old_plan = ema._update_groups
    with pytest.raises(ValueError, match=match):
        ema.rebind(second)
    assert ema._update_groups is old_plan
    with torch.no_grad():
        first.weight.fill_(5.0)
    expected = ema.shadow_params["weight"].lerp(first.weight.detach(), 0.5)
    ema.update()
    torch.testing.assert_close(ema.shadow_params["weight"], expected)


@pytest.mark.parametrize("mismatch", ["names", "dtype"])
def test_rejected_rebind_preserves_plan(mismatch: str) -> None:
    """Reject changed structure before committing any new parameter references."""
    first = torch.nn.Linear(2, 2, bias=False)
    ema = ModelEMA(first, decay=0.5)
    second = torch.nn.Linear(2, 2, bias=mismatch == "names")
    if mismatch == "dtype":
        second.double()
    expected_error = KeyError if mismatch == "names" else ValueError
    with pytest.raises(expected_error, match=r"keys|weight"):
        ema.rebind(second)
    with torch.no_grad():
        first.weight.add_(2.0)
    expected = ema.shadow_params["weight"].lerp(first.weight.detach(), 0.5)
    ema.update()
    torch.testing.assert_close(ema.shadow_params["weight"], expected)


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
    # Separate copies from an archive must still describe one shared tensor.
    state["model"]["right.weight"] = state["model"]["left.weight"].clone()
    ids = {name: id(tensor) for name, tensor in ema.shadow_params.items()}
    ema.update()
    ema.load_state_dict(state)
    assert ids == {name: id(tensor) for name, tensor in ema.shadow_params.items()}
    resumed = ModelEMA(models, decay=0.5, state=state)
    before = left.weight.detach().clone()
    with ema.apply_shadow(models):
        torch.testing.assert_close(left.weight, expected["left.weight"])
    torch.testing.assert_close(left.weight, before)
    ema.update()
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
    model.register_parameter("weight", torch.nn.Parameter(torch.ones(2, 1, 3)))
    ema = ModelEMA(model, decay=0.5)
    model.weight = torch.nn.Parameter(
        torch.full((2, 3), 5.0).as_strided((2, 1, 3), (3, 123, 1))
    )
    ema.rebind(model)
    assert not ema._update_fallback
    ema.update()
    torch.testing.assert_close(ema.shadow_params["weight"], torch.full((2, 1, 3), 3.0))


def test_rejected_rebind_after_compatible_parameter() -> None:
    """A late validation error must not partially replace the update plan."""
    first = torch.nn.Linear(2, 2)
    second = torch.nn.Linear(2, 2)
    second.bias = torch.nn.Parameter(torch.ones(1))
    ema = ModelEMA(first, decay=0.5)
    with pytest.raises(ValueError, match=r"bias.*shape mismatch"):
        ema.rebind(second)
    with torch.no_grad():
        first.weight.fill_(3.0)
        first.bias.fill_(5.0)
        second.weight.fill_(7.0)
        second.bias.fill_(9.0)
    expected = {
        name: ema.shadow_params[name].lerp(param.detach(), 0.5)
        for name, param in first.named_parameters()
    }
    ema.update()
    for name, tensor in expected.items():
        torch.testing.assert_close(ema.shadow_params[name], tensor)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA unavailable"
            ),
        ),
    ],
)
def test_colliding_multitask_names_preserve_scalar_order(device: str) -> None:
    """Colliding flattened keys retain sequential EMA semantics without races."""
    nested = torch.nn.Module()
    nested.add_module("b", torch.nn.Linear(3, 2, bias=False, device=device))
    direct = torch.nn.Linear(3, 2, bias=False, device=device)
    unique = torch.nn.Linear(3, 2, bias=False, device=device)
    # Deliberately reverse dictionary insertion order: binding sorts task names.
    models = {"z": unique, "a.b": direct, "a": nested}
    ema = ModelEMA(models, decay=0.5)
    collision = ema.shadow_params["a.b.weight"]
    assert len(ema._update_fallback) == 2
    assert all(shadow is collision for shadow, _ in ema._update_fallback)
    grouped_shadows = [
        shadow for shadows, _ in ema._update_groups for shadow in shadows
    ]
    assert len(grouped_shadows) == 1
    assert grouped_shadows[0] is ema.shadow_params["z.weight"]
    expected = {name: shadow.clone() for name, shadow in ema.shadow_params.items()}
    values = torch.arange(6, dtype=torch.float32, device=device).reshape(2, 3)
    for step in range(3):
        if step == 1:
            nested.b = torch.nn.Linear(3, 2, bias=False, device=device)
            direct = torch.nn.Linear(3, 2, bias=False, device=device)
            models["a.b"] = direct
            ema.rebind(models)
        with torch.no_grad():
            nested.b.weight.copy_(values + step)
            direct.weight.copy_(values * 3 - step)
            unique.weight.copy_(values * 2 + step)
            for key in sorted(models):
                for name, param in models[key].named_parameters():
                    expected[f"{key}.{name}"].lerp_(param, 0.5)
        ema.update()
        for name, shadow in ema.shadow_params.items():
            torch.testing.assert_close(shadow, expected[name])
    state = ema.state_dict()
    torch.testing.assert_close(
        state["model"]["a.b.weight"], expected["a.b.weight"].cpu()
    )


@pytest.mark.parametrize(("shared", "raise_inside"), [(True, False), (False, True)])
def test_apply_shadow_restores_colliding_names(
    shared: bool, raise_inside: bool
) -> None:
    """Restore distinct or shared parameters even after an exceptional exit."""
    nested = torch.nn.Module()
    nested.add_module("b", torch.nn.Linear(3, 2, bias=False))
    direct = torch.nn.Linear(3, 2, bias=False)
    if shared:
        direct.weight = nested.b.weight
    with torch.no_grad():
        nested.b.weight.copy_(torch.arange(6, dtype=torch.float32).reshape(2, 3))
        if not shared:
            direct.weight.copy_(nested.b.weight + 10.0)
    models = {"a": nested, "a.b": direct}
    original_nested = nested.b.weight.detach().clone()
    original_direct = direct.weight.detach().clone()
    ema = ModelEMA(models, decay=0.5)
    ema.shadow_params["a.b.weight"].fill_(-1.0)

    def apply() -> None:
        with ema.apply_shadow(models):
            torch.testing.assert_close(
                nested.b.weight, torch.full_like(original_nested, -1.0)
            )
            torch.testing.assert_close(
                direct.weight, torch.full_like(original_direct, -1.0)
            )
            if raise_inside:
                raise RuntimeError("validation failed")

    if raise_inside:
        with pytest.raises(RuntimeError, match="validation failed"):
            apply()
    else:
        apply()
    torch.testing.assert_close(nested.b.weight, original_nested)
    torch.testing.assert_close(direct.weight, original_direct)
    assert (nested.b.weight is direct.weight) == shared
