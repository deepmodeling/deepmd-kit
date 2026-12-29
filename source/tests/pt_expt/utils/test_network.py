# SPDX-License-Identifier: LGPL-3.0-or-later
"""Layer registration and numerical parity of the pt_expt networks."""

import numpy as np
import pytest
import torch

from deepmd.dpmodel.nn.network import EmbeddingNet as DPEmbeddingNet
from deepmd.dpmodel.nn.network import FittingNet as DPFittingNet
from deepmd.pt_expt.common import (
    dpmodel_setattr,
)
from deepmd.pt_expt.nn.network import (
    EmbeddingNet,
    FittingNet,
    LayerNorm,
    NativeLayer,
)
from deepmd.pt_expt.runtime import (
    env,
)

from ...seed import (
    GLOBAL_SEED,
)


@pytest.mark.parametrize("trainable", [True, False])
def test_native_layer_clears_weight_on_none(trainable: bool) -> None:
    layer = NativeLayer(2, 3, trainable=trainable)
    weights = layer._parameters if trainable else layer._buffers
    assert layer.w is not None
    assert weights["w"] is layer.w
    layer.w = None
    assert layer.w is None
    assert weights.get("w") is None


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
def test_network_conversion_and_round_trip(
    network: type, reference: type, dimensions: dict, width: int
) -> None:
    """Construction, automatic conversion and deserialization preserve the network."""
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
    handled, converted = dpmodel_setattr(torch.nn.Module(), "network", dp_model)
    assert not handled
    restored = network.deserialize(model.serialize())
    for net in (model, converted, restored):
        assert isinstance(net, network)
        assert isinstance(net.layers, torch.nn.ModuleList)
        assert all(isinstance(layer, NativeLayer) for layer in net.layers)

    values = np.random.default_rng(GLOBAL_SEED).standard_normal((5, 4))
    x = torch.from_numpy(values).to(env.DEVICE)
    result = model(x)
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
