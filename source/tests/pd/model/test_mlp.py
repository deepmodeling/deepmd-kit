# SPDX-License-Identifier: LGPL-3.0-or-later
import itertools
import unittest

import numpy as np
import paddle

from deepmd.dpmodel.nn.network import EmbeddingNet as DPEmbeddingNet
from deepmd.dpmodel.nn.network import FittingNet as DPFittingNet
from deepmd.dpmodel.nn.network import (
    NativeLayer,
    NativeNet,
)
from deepmd.pd.model.network.mlp import (
    MLP,
    EmbeddingNet,
    FittingNet,
    MLPLayer,
)
from deepmd.pd.utils import (
    env,
)
from deepmd.pd.utils.env import (
    PRECISION_DICT,
)


def get_tols(prec: str) -> tuple[float, float]:
    if prec in ["single", "float32"]:
        rtol, atol = 0.0, 1e-4
    elif prec in ["double", "float64"]:
        rtol, atol = 0.0, 1e-12
    # elif prec in ["half", "float16"]:
    #   rtol, atol=1e-2, 0
    else:
        raise ValueError(f"unknown prec {prec}")
    return rtol, atol


def _check_network(
    network: paddle.nn.Layer, native_type: type, shape: list[int], precision: str
) -> None:
    rtol, atol = get_tols(precision)
    values = (
        paddle.arange(np.prod(shape), dtype=PRECISION_DICT[precision])
        .to(device=env.DEVICE)
        .reshape(shape)
    )
    native = native_type.deserialize(network.serialize())
    restored = type(network).deserialize(network.serialize()).to(env.DEVICE)
    actual = network.forward(values).detach().cpu().numpy()
    np.testing.assert_allclose(
        actual, native.call(values.detach().cpu().numpy()), rtol=rtol, atol=atol
    )
    np.testing.assert_allclose(
        actual, restored.forward(values).detach().cpu().numpy(), rtol=rtol, atol=atol
    )
    paddle.jit.to_static(network)
    paddle.jit.to_static(restored)


class TestMLP(unittest.TestCase):
    def test_match_native_layer(self) -> None:
        # Equal and doubled widths permit skip connections and time steps.
        # Other widths exercise the ordinary projection in both directions.
        cases = (
            (5, 5, True, True, "tanh", True, []),
            (5, 5, False, False, "none", True, [4]),
            (5, 5, True, True, "none", False, [3, 2]),
            (5, 10, False, True, "tanh", True, [3, 2]),
            (5, 10, True, False, "none", True, []),
            (5, 10, False, False, "tanh", False, [4]),
            (5, 8, True, True, "none", True, [4]),
            (8, 5, False, False, "tanh", False, [3, 2]),
        )
        for case, precision in itertools.product(cases, ["float32", "double"]):
            with self.subTest(case=case, precision=precision):
                nin, nout, bias, dt, activation, residual, prefix = case
                layer = MLPLayer(
                    nin, nout, bias, dt, activation, residual, precision=precision
                ).to(env.DEVICE)
                _check_network(layer, NativeLayer, [*prefix, nin], precision)

    def test_match_native_net(self) -> None:
        cases = (
            ([2, 2, 4, 8], True, True, "tanh", True, [3, 2]),
            ([2, 2, 4, 8], False, False, "none", False, []),
            ([1, 3, 3], False, True, "none", True, [4]),
            ([1, 3, 3], True, False, "tanh", False, [3, 2]),
        )
        for case, precision in itertools.product(cases, ["float32", "double"]):
            with self.subTest(case=case, precision=precision):
                dims, bias, dt, activation, residual, prefix = case
                layers = [
                    MLPLayer(
                        nin, nout, bias, dt, activation, residual, precision=precision
                    ).serialize()
                    for nin, nout in itertools.pairwise(dims)
                ]
                net = MLP(layers).to(env.DEVICE)
                _check_network(net, NativeNet, [*prefix, dims[0]], precision)

    def test_match_embedding_net(self) -> None:
        cases = (
            (1, [24, 48, 96], "tanh", True),
            (3, [24, 48, 96], "none", False),
            (1, [24, 36], "none", True),
            (3, [24, 36], "tanh", False),
        )
        for case, precision in itertools.product(cases, ["float32", "double"]):
            with self.subTest(case=case, precision=precision):
                nin, neuron, activation, dt = case
                net = EmbeddingNet(nin, neuron, activation, dt, precision).to(
                    env.DEVICE
                )
                _check_network(net, DPEmbeddingNet, [nin], precision)

    def test_match_fitting_net(self) -> None:
        cases = (
            (1, 1, [24, 48, 96], "tanh", True),
            (3, 5, [24, 48, 96], "none", False),
            (1, 5, [24, 36], "none", True),
            (3, 1, [24, 36], "tanh", False),
        )
        for case, precision, bias in itertools.product(
            cases, ["float32", "double"], [True, False]
        ):
            with self.subTest(case=case, precision=precision, bias=bias):
                nin, nout, neuron, activation, dt = case
                net = FittingNet(
                    nin,
                    nout,
                    neuron=neuron,
                    activation_function=activation,
                    resnet_dt=dt,
                    precision=precision,
                    bias_out=bias,
                ).to(env.DEVICE)
                _check_network(net, DPFittingNet, [nin], precision)
