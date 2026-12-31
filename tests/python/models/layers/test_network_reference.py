# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest

import numpy as np

from deepmd.dpmodel.nn.network import (
    EmbeddingNet,
    FittingNet,
    NativeLayer,
    NativeNet,
    NetworkCollection,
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
            expected = x @ layer.w
            if bias:
                expected += layer.b
            if activation == "tanh":
                expected = np.tanh(expected)
            if residual and width in (shape[-1], 2 * shape[-1]):
                if timestep:
                    expected *= layer.idt
                expected += x if width == shape[-1] else np.concatenate([x, x], axis=-1)
            np.testing.assert_allclose(y, expected)

    def test_shape_error(self) -> None:
        for key in ("b", "idt"):
            record = NativeLayer(2, 3).serialize()
            record["@variables"][key] = np.zeros(2)
            with self.assertRaisesRegex(ValueError, f"shape of {key}"):
                NativeLayer.deserialize(record)
            record = NativeLayer(2, 2, use_timestep=True).serialize()
            del record["@variables"][key]
            with self.assertRaisesRegex(ValueError, f"stored {key}"):
                NativeLayer.deserialize(record)


class TestNativeNet(unittest.TestCase):
    def test_layer_record(self) -> None:
        """The portable network preserves distinct weights and layer options."""
        layers = [
            {
                "activation_function": "tanh",
                "resnet": True,
                "@variables": {
                    "w": np.full((width, width + 1), float(width)),
                    "b": np.full(width + 1, -float(width)),
                },
            }
            for width in (2, 3)
        ]
        network = NativeNet.deserialize({"layers": layers})
        for index, (record, source) in enumerate(
            zip(network.serialize()["layers"], layers, strict=True)
        ):
            for name in ("w", "b"):
                target = source["@variables"][name]
                np.testing.assert_array_equal(getattr(network[index], name), target)
                np.testing.assert_array_equal(record["@variables"][name], target)
            assert record["activation_function"] == "tanh"
            assert record["resnet"]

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

    def test_missing_hidden_layer(self) -> None:
        record = FittingNet(3, 2, neuron=[3, 3]).serialize()
        del record["layers"][1]
        with self.assertRaisesRegex(ValueError, "Expected 3 layers"):
            FittingNet.deserialize(record)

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
