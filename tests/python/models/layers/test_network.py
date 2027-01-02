# SPDX-License-Identifier: LGPL-3.0-or-later
"""Layer registration, derivatives and numerical behavior of networks."""

import numpy as np
import pytest
import torch

from deepmd.dpmodel.definition.precision import (
    PRECISION_DICT,
)
from deepmd.dpmodel.nn.layers.network import (
    EmbeddingNet,
    FittingNet,
    LayerNorm,
    NativeLayer,
    NativeNet,
    NetworkCollection,
)
from deepmd.tensors.device import (
    default_device,
)
from tests.cases.data.seed import (
    GLOBAL_SEED,
)


@pytest.mark.parametrize(
    ("trainable", "precision"),
    [(True, "float64"), (False, "float64"), (True, "bfloat16")],
)
def test_native_layer_storage(trainable: bool, precision: str) -> None:
    layer = NativeLayer(2, 3, trainable=trainable, precision=precision)
    assert layer.w is not None
    assert dict(layer.named_parameters())["w"] is layer.w
    assert layer.w.requires_grad is trainable
    # Each instance owns its restored weights, even on the same CPU.
    record = layer.serialize()
    other = NativeLayer.deserialize(record)
    assert other.w is not None
    torch.testing.assert_close(other.w, layer.w)
    assert other.w.data_ptr() != layer.w.data_ptr()
    layer.w = None
    assert layer.w is None
    assert "w" not in dict(layer.named_parameters())


@pytest.mark.parametrize("precision", ["float16", "bfloat16"])
def test_layer_norm_half_precision(precision: str) -> None:
    """Large finite inputs retain the normalized signal and its derivatives."""
    layer = LayerNorm(3, precision=precision).to(default_device())
    values = np.array(
        [[-1000, 1000, 0], [-2, 1, 3], [3, 3, 3]], dtype=PRECISION_DICT[precision]
    )
    x = torch.tensor(
        values.astype(np.float32),
        dtype=layer.w.dtype,
        device=default_device(),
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


@pytest.mark.filterwarnings("error:var.*degrees of freedom")
def test_layer_norm_empty_rows() -> None:
    """Empty batches preserve the gradient path to the affine parameters."""
    layer = LayerNorm(4, precision="float64").to(default_device())
    x = torch.empty(
        2, 0, 4, dtype=torch.float64, device=default_device(), requires_grad=True
    )
    y = layer(x)
    torch.testing.assert_close(y, x)
    for grad in torch.autograd.grad(y.sum(), (x, layer.w, layer.b)):
        torch.testing.assert_close(grad, torch.zeros_like(grad))


@pytest.mark.parametrize(
    ("network", "dimensions", "width"),
    [
        (EmbeddingNet, {"neuron": [8, 16, 32]}, 32),
        (FittingNet, {"neuron": [8, 16], "out_dim": 1}, 1),
    ],
)
def test_network_construction_and_round_trip(
    network: type, dimensions: dict, width: int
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
    restored = network.deserialize(model.serialize())
    for net in (model, restored):
        assert isinstance(net, network)
        assert isinstance(net.layers, torch.nn.ModuleList)
        assert all(isinstance(layer, NativeLayer) for layer in net.layers)

    values = np.random.default_rng(GLOBAL_SEED).standard_normal((5, 4))
    x = torch.from_numpy(values).to(default_device())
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
    """Each optimizer slot has one checkpoint key in element order."""
    collection = NetworkCollection(1, 2, network_type="embedding_network")
    for index in (1, 0):
        collection[index] = EmbeddingNet(2, [4], bias=False, seed=index)
    state = collection.state_dict(keep_vars=True)
    names = [f"{index}.layers.0.w" for index in range(2)]
    assert list(dict(collection.named_parameters())) == [
        f"_module_networks.{name}" for name in names
    ]
    assert list(state) == list(dict(collection.named_parameters()))
    for index, name in enumerate(names):
        assert state[f"_module_networks.{name}"] is collection[index][0].w
    restored = NetworkCollection(1, 2, network_type="embedding_network")
    for index in range(2):
        restored[index] = EmbeddingNet(2, [4], bias=False, seed=index + 2)
    restored.load_state_dict(state, strict=True)
    for index in range(2):
        torch.testing.assert_close(restored[index][0].w, collection[index][0].w)


@pytest.mark.parametrize(
    ("shape", "width", "bias", "timestep", "residual"),
    [
        ((5,), 5, True, True, True),
        ((4, 5), 10, False, True, True),
        ((3, 2, 5), 5, False, False, False),
        ((4, 5), 9, True, True, True),
    ],
)
def test_affine_residual(
    shape: tuple[int, ...], width: int, bias: bool, timestep: bool, residual: bool
) -> None:
    """An incompatible residual width suppresses both the skip and its timestep."""
    layer = NativeLayer(
        shape[-1],
        width,
        bias=bias,
        use_timestep=timestep,
        resnet=residual,
        activation_function="tanh",
        precision="float64",
        seed=GLOBAL_SEED,
    )
    x = np.arange(np.prod(shape), dtype=np.float64).reshape(shape)
    weights = layer.serialize()["@variables"]
    expected = x @ weights["w"]
    if bias:
        expected += weights["b"]
    expected = np.tanh(expected)
    if residual and width in (shape[-1], 2 * shape[-1]):
        if timestep:
            expected *= weights["idt"]
        expected += x if width == shape[-1] else np.concatenate([x, x], axis=-1)
    actual = layer(torch.from_numpy(x).to(layer.w.device))
    np.testing.assert_allclose(actual.detach().cpu().numpy(), expected)


def test_network_dimensions() -> None:
    """Stored vectors and adjacent layers must agree with the declared widths."""
    for key in ("b", "idt"):
        record = NativeLayer(2, 3).serialize()
        record["@variables"][key] = np.zeros(2)
        with pytest.raises(ValueError, match=f"shape of {key}"):
            NativeLayer.deserialize(record)
        record = NativeLayer(2, 2, use_timestep=True).serialize()
        del record["@variables"][key]
        with pytest.raises(ValueError, match=f"stored {key}"):
            NativeLayer.deserialize(record)
    with pytest.raises(ValueError, match="does not match the dim of layer"):
        NativeNet([NativeLayer(2, 3), NativeLayer(2, 3)])
    record = FittingNet(3, 2, neuron=[3, 3]).serialize()
    del record["layers"][1]
    with pytest.raises(ValueError, match="Expected 3 layers"):
        FittingNet.deserialize(record)


def test_empty_embedding_is_identity() -> None:
    net = EmbeddingNet(4, neuron=[], resnet_dt=True, precision="float64")
    x = torch.arange(20, dtype=torch.float64).reshape(5, 4)
    assert net(x) is x


def test_pair_network_order() -> None:
    """The first type index varies fastest in a complete pair collection."""
    networks = NetworkCollection(ndim=2, ntypes=2)
    for index, key in enumerate(((0, 0), (1, 0), (0, 1), (1, 1))):
        with pytest.raises(RuntimeError, match="not found"):
            networks.check_completeness()
        networks[key] = NativeNet([NativeLayer(2, 3, seed=index)])
        assert networks[index] is networks[key]
    networks.check_completeness()
