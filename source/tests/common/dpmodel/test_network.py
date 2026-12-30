# SPDX-License-Identifier: LGPL-3.0-or-later
import textwrap
import unittest

import numpy as np

from deepmd.dpmodel.nn.network import (
    EmbeddingNet,
    FittingNet,
    NativeLayer,
    NativeNet,
    NetworkCollection,
    aggregate,
)
from deepmd.dpmodel.serialization import (
    Node,
)


class TestNativeLayer(unittest.TestCase):
    def test_roundtrip(self) -> None:
        # Residuals support equal and doubled widths. Other widths ignore the
        # timestep request and use the affine output without a skip connection.
        for shape, width, bias, timestep, activation, residual, dtype in (
            ((5,), 5, True, True, "tanh", True, "float64"),
            ((4, 5), 10, False, True, "none", True, "float32"),
            ((3, 2, 5), 5, False, False, "tanh", False, "float32"),
            ((4, 5), 9, True, True, "none", True, "float64"),
            ((3, 2, 9), 5, True, False, "tanh", False, "float64"),
        ):
            layer = NativeLayer(
                shape[-1],
                width,
                bias=bias,
                use_timestep=timestep,
                activation_function=activation,
                resnet=residual,
                precision=dtype,
                seed=42,
            )
            restored = NativeLayer.deserialize(layer.serialize())
            x = np.arange(np.prod(shape), dtype=dtype).reshape(shape)
            y = restored.call(x)
            self.assertEqual(y.shape, (*shape[:-1], width))
            self.assertEqual(y.dtype, x.dtype)
            np.testing.assert_allclose(y, layer.call(x))

    def test_shape_error(self) -> None:
        for key in ("b", "idt"):
            record = NativeLayer(2, 3).serialize()
            record["@variables"][key] = np.zeros(2)
            with self.assertRaisesRegex(ValueError, f"shape of {key}"):
                NativeLayer.deserialize(record)


class TestNativeNet(unittest.TestCase):
    def setUp(self) -> None:
        self.w0 = np.full((2, 3), 3.0)
        self.b0 = np.full((3,), 4.0)
        self.w1 = np.full((3, 4), 3.0)
        self.b1 = np.full((4,), 4.0)

    def test_serialize(self) -> None:
        network = NativeNet(
            [
                NativeLayer(2, 3).serialize(),
                NativeLayer(3, 4).serialize(),
            ]
        )
        network[1]["w"] = self.w1
        network[1]["b"] = self.b1
        network[0]["w"] = self.w0
        network[0]["b"] = self.b0
        network[1]["activation_function"] = "tanh"
        network[0]["activation_function"] = "tanh"
        network[1]["resnet"] = True
        network[0]["resnet"] = True
        jdata = network.serialize()
        np.testing.assert_array_equal(jdata["layers"][0]["@variables"]["w"], self.w0)
        np.testing.assert_array_equal(jdata["layers"][0]["@variables"]["b"], self.b0)
        np.testing.assert_array_equal(jdata["layers"][1]["@variables"]["w"], self.w1)
        np.testing.assert_array_equal(jdata["layers"][1]["@variables"]["b"], self.b1)
        np.testing.assert_array_equal(jdata["layers"][0]["activation_function"], "tanh")
        np.testing.assert_array_equal(jdata["layers"][1]["activation_function"], "tanh")
        np.testing.assert_array_equal(jdata["layers"][0]["resnet"], True)
        np.testing.assert_array_equal(jdata["layers"][1]["resnet"], True)

    def test_deserialize(self) -> None:
        network = NativeNet.deserialize(
            {
                "layers": [
                    {
                        "activation_function": "tanh",
                        "resnet": True,
                        "@variables": {"w": self.w0, "b": self.b0},
                    },
                    {
                        "activation_function": "tanh",
                        "resnet": True,
                        "@variables": {"w": self.w1, "b": self.b1},
                    },
                ],
            }
        )
        np.testing.assert_array_equal(network[0]["w"], self.w0)
        np.testing.assert_array_equal(network[0]["b"], self.b0)
        np.testing.assert_array_equal(network[1]["w"], self.w1)
        np.testing.assert_array_equal(network[1]["b"], self.b1)
        np.testing.assert_array_equal(network[0]["activation_function"], "tanh")
        np.testing.assert_array_equal(network[1]["activation_function"], "tanh")
        np.testing.assert_array_equal(network[0]["resnet"], True)
        np.testing.assert_array_equal(network[1]["resnet"], True)

    def test_shape_error(self) -> None:
        layer = NativeLayer(2, 3).serialize()
        with self.assertRaisesRegex(ValueError, "does not match the dim of layer"):
            NativeNet.deserialize({"layers": [layer, layer]})


class TestNetworkRoundtrip(unittest.TestCase):
    def test_embedding_and_fitting_layers(self) -> None:
        for network, width, trainable in (
            (EmbeddingNet(4, [8, 16], resnet_dt=True, seed=42), 16, [True, True]),
            (
                EmbeddingNet(
                    4,
                    [8, 16],
                    activation_function="none",
                    precision="single",
                    trainable=[True, False],
                    seed=42,
                ),
                16,
                [True, False],
            ),
            (
                FittingNet(
                    4,
                    3,
                    [8, 16],
                    resnet_dt=True,
                    bias_out=True,
                    trainable=[False, False, True],
                    seed=42,
                ),
                3,
                [False, False, True],
            ),
            (
                FittingNet(
                    4,
                    1,
                    [8, 16],
                    activation_function="none",
                    precision="single",
                    bias_out=False,
                    trainable=False,
                    seed=42,
                ),
                1,
                [False, False, False],
            ),
        ):
            restored = type(network).deserialize(network.serialize())
            for model in (network, restored):
                self.assertEqual([layer.trainable for layer in model.layers], trainable)
            x = np.arange(20, dtype=network.layers[0].w.dtype).reshape(5, 4)
            for inputs in (x[0], x):
                y = restored.call(inputs)
                self.assertEqual(y.shape, (*inputs.shape[:-1], width))
                self.assertEqual(y.dtype, inputs.dtype)
                np.testing.assert_allclose(y, network.call(inputs))

    def test_empty_embedding_is_identity(self) -> None:
        net = EmbeddingNet(4, neuron=[], resnet_dt=True, precision="float64")
        restored = EmbeddingNet.deserialize(net.serialize())
        self.assertEqual(restored.in_dim, 4)
        self.assertEqual(restored.neuron, [])
        self.assertEqual(len(restored.layers), 0)
        x = np.arange(20, dtype=np.float64).reshape(5, 4)
        np.testing.assert_allclose(restored.call(x), x)


class TestNetworkCollection(unittest.TestCase):
    def test_completeness_and_type_order(self) -> None:
        # The first type index varies fastest in the serialized collection.
        for keys in ([()], [(0,), (1,)], [(0, 0), (1, 0), (0, 1), (1, 1)]):
            networks = NetworkCollection(ndim=len(keys[0]), ntypes=2)
            for index, key in enumerate(keys):
                with self.assertRaises(RuntimeError):
                    networks.check_completeness()
                layer = NativeLayer(2, 3, seed=index)
                networks[key] = {"layers": [layer.serialize()]}
            networks.check_completeness()
            data = networks.serialize()
            restored = NetworkCollection.deserialize(data)
            np.testing.assert_equal(restored.serialize(), data)
            for index, key in enumerate(keys):
                np.testing.assert_equal(
                    restored[key].serialize(), data["networks"][index]
                )


def test_aggregate_with_empty_owners() -> None:
    data = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    owners = np.array([0, 2, 2], dtype=np.int64)
    for average, pair in ((True, [4.0, 5.0]), (False, [8.0, 10.0])):
        output = aggregate(data, owners, average=average, num_owner=4)
        np.testing.assert_allclose(output, [[1.0, 2.0], [0.0, 0.0], pair, [0.0, 0.0]])


def test_node_display() -> None:
    layer = {
        "activation_function": "tanh",
        "resnet": True,
        "@variables": {"w": np.full((3, 2), 3.0), "b": np.full((3,), 4.0)},
    }
    model = {"@class": "some_class", "type": "some_type", "layers": [layer, layer]}
    expected = textwrap.dedent("""\
        some_class some_type (size=18)
        └──layers -> ListNode (size=18)
           └──0, 1 -> Node (size=9)""")
    assert str(Node.deserialize(model)) == expected
