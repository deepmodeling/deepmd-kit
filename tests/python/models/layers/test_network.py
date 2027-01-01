# SPDX-License-Identifier: LGPL-3.0-or-later
"""Layer registration and numerical parity of the trainable networks."""

import numpy as np
import pytest
import torch

from deepmd.dpmodel.nn.network import EmbeddingNet as DPEmbeddingNet
from deepmd.dpmodel.nn.network import FittingNet as DPFittingNet
from deepmd.dpmodel.nn.network import LayerNorm as DPLayerNorm
from deepmd.dpmodel.precision import (
    PRECISION_DICT,
)
from deepmd.execution.layers.network import (
    EmbeddingNet,
    FittingNet,
    LayerNorm,
    NativeLayer,
    NetworkCollection,
)
from deepmd.execution.runtime import (
    env,
)

from ....cases.seed import (
    GLOBAL_SEED,
)


@pytest.mark.parametrize(
    ("trainable", "precision"),
    [(True, "float64"), (False, "float64"), (True, "bfloat16")],
)
def test_native_layer_storage(trainable: bool, precision: str) -> None:
    layer = NativeLayer(2, 3, trainable=trainable, precision=precision)
    weights = layer.named_parameters if trainable else layer.named_buffers
    assert layer.w is not None
    assert dict(weights())["w"] is layer.w
    # Each instance owns its restored weights, even on the same CPU.
    record = layer.serialize()
    other = NativeLayer.deserialize(record)
    assert other.w is not None
    torch.testing.assert_close(other.w, layer.w)
    assert other.w.data_ptr() != layer.w.data_ptr()
    layer.w = None
    assert layer.w is None
    assert "w" not in dict(weights())


@pytest.mark.parametrize("precision", ["float16", "bfloat16"])
def test_layer_norm_half_precision(precision: str) -> None:
    """Large finite inputs retain the normalized signal and its derivatives."""
    layer = LayerNorm(3, precision=precision).to(env.DEVICE)
    reference = DPLayerNorm.deserialize(layer.serialize())
    values = np.array(
        [[-1000, 1000, 0], [-2, 1, 3], [3, 3, 3]], dtype=PRECISION_DICT[precision]
    )
    x = torch.tensor(
        values.astype(np.float32),
        dtype=layer.w.dtype,
        device=env.DEVICE,
        requires_grad=True,
    )
    # Compute the reference moments in double precision. The symmetric
    # row has an exact zero mean, even though its FP16 variance overflows.
    coordinates = x.double()
    centered = coordinates - coordinates.mean(dim=-1, keepdim=True)
    variance = centered.square().mean(dim=-1, keepdim=True)
    expected = (centered * torch.rsqrt(variance + layer.eps)).to(x.dtype)
    actual = layer(x)
    torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)
    (grad,) = torch.autograd.grad(actual[:, 0].sum(), x)
    (target,) = torch.autograd.grad(expected[:, 0].sum(), x)
    torch.testing.assert_close(grad, target)
    result = reference(values)
    assert result.dtype == values.dtype
    np.testing.assert_array_equal(
        result.astype(np.float32), expected.detach().float().cpu().numpy()
    )


@pytest.mark.filterwarnings("error:var.*degrees of freedom")
def test_layer_norm_empty_rows() -> None:
    """Empty batches preserve the gradient path to the affine parameters."""
    layer = LayerNorm(4, precision="float64").to(env.DEVICE)
    x = torch.empty(2, 0, 4, dtype=torch.float64, device=env.DEVICE, requires_grad=True)
    y = layer(x)
    torch.testing.assert_close(y, x)
    for grad in torch.autograd.grad(y.sum(), (x, layer.w, layer.b)):
        torch.testing.assert_close(grad, torch.zeros_like(grad))


@pytest.mark.parametrize(
    ("network", "reference", "dimensions", "width"),
    [
        (EmbeddingNet, DPEmbeddingNet, {"neuron": [8, 16, 32]}, 32),
        (FittingNet, DPFittingNet, {"neuron": [8, 16], "out_dim": 1}, 1),
    ],
)
def test_network_construction_and_round_trip(
    network: type, reference: type, dimensions: dict, width: int
) -> None:
    """Construction and portable records preserve the registered network."""
    config = {
        "in_dim": 4,
        **dimensions,
        "activation_function": "tanh",
        "resnet_dt": True,
        "precision": "float64",
        "seed": GLOBAL_SEED,
    }
    model = network(**config)
    dp_model = reference(**config)
    converted = network.deserialize(dp_model.serialize())
    restored = network.deserialize(model.serialize())
    for net in (model, converted, restored):
        assert isinstance(net, network)
        assert isinstance(net.layers, torch.nn.ModuleList)
        assert all(isinstance(layer, NativeLayer) for layer in net.layers)

    values = np.random.default_rng(GLOBAL_SEED).standard_normal((5, 4))
    x = torch.from_numpy(values).to(env.DEVICE)
    calls = []
    with model[0].register_forward_hook(
        lambda layer, inputs, output: calls.append(layer)
    ):
        result = model(x)
    assert calls == [model[0]]
    gradients = torch.autograd.grad(result.sum(), tuple(model.parameters()))
    assert all(torch.isfinite(grad).all() for grad in gradients)
    assert result.shape == (5, width)
    assert result.dtype == torch.float64
    np.testing.assert_allclose(
        dp_model.call(values), result.detach().cpu().numpy(), rtol=1e-10, atol=1e-10
    )
    torch.testing.assert_close(converted(x), result, rtol=1e-10, atol=1e-10)
    torch.testing.assert_close(restored(x), result, rtol=1e-7, atol=0)


@pytest.mark.parametrize("trainable", [True, False])
def test_embedding_net_trainable_parameters(trainable: bool) -> None:
    net = EmbeddingNet(
        in_dim=4,
        neuron=[8, 16, 32],
        activation_function="tanh",
        resnet_dt=True,
        precision="float64",
        trainable=trainable,
        seed=GLOBAL_SEED,
    )
    assert any(p.requires_grad for p in net.parameters()) == trainable
    for layer in net.layers:
        assert layer.w.requires_grad == trainable
        assert layer.b.requires_grad == trainable


def test_network_collection_checkpoint_paths() -> None:
    """Type order determines optimizer slots and both stored aliases."""
    collection = NetworkCollection(1, 2, network_type="embedding_network")
    for index in (1, 0):
        collection[index] = EmbeddingNet(2, [4], bias=False, seed=index)
    state = collection.state_dict(keep_vars=True)
    names = [f"{index}.layers.0.w" for index in range(2)]
    assert list(dict(collection.named_parameters())) == [
        f"_module_networks.{name}" for name in names
    ]
    for index, name in enumerate(names):
        assert state[f"_module_networks.{name}"] is collection[index][0].w
        assert state[f"_networks.{name}"] is collection[index][0].w
    restored = NetworkCollection(1, 2, network_type="embedding_network")
    for index in range(2):
        restored[index] = EmbeddingNet(2, [4], bias=False, seed=index + 2)
    restored.load_state_dict(state, strict=True)
    for index in range(2):
        torch.testing.assert_close(restored[index][0].w, collection[index][0].w)
