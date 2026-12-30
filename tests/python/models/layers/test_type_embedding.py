# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest
from collections.abc import (
    Callable,
)
from typing import (
    Any,
)

import numpy as np
import pytest

from deepmd.dpmodel.array_api import (
    to_numpy_array,
)
from deepmd.dpmodel.nn.type_embed import TypeEmbedNet as TypeEmbedNetDP

from ....cases.seed import (
    GLOBAL_SEED,
)
from ...support.serialization import (
    INSTALLED_TORCH,
    PortableRecordTest,
    parameterized_cases,
)

if INSTALLED_TORCH:
    import torch

    from deepmd.execution.layers.network import TypeEmbedNet as TypeEmbedNetTorch
else:
    TypeEmbedNetTorch = None


@parameterized_cases(
    ("float64", True, True, True, True),
    ("float32", False, True, False, False),
    ("float64", True, False, False, False),
)
class TestTypeEmbedding(PortableRecordTest, unittest.TestCase):
    """Check padding and bias for electronic and learned type embeddings."""

    dp_class = TypeEmbedNetDP
    torch_class = TypeEmbedNetTorch

    def setUp(self) -> None:
        precision, padding, electronic, bias, residual = self.param
        self.data = {
            "neuron": [2, 4, 4],
            "resnet_dt": residual,
            "precision": precision,
            "use_econf_tebd": electronic,
            "use_tebd_bias": bias,
            "seed": 20240327,
        }
        self.additional_data = {
            "ntypes": 2,
            "padding": padding,
            "type_map": ["O", "H"] if electronic else None,
        }
        if precision == "float32":
            self.rtol = self.atol = 1e-4

    def evaluate(self, model: Any, asarray: Callable) -> np.ndarray:
        # A type embedding has no array input to select its namespace.
        table = model()
        self.assertIsInstance(table, type(asarray(np.empty(0))))
        result = to_numpy_array(table)
        self.assertEqual(result.shape, (2 + int(self.additional_data["padding"]), 4))
        if self.additional_data["padding"]:
            np.testing.assert_array_equal(result[-1], 0.0)
        return result


@unittest.skipUnless(INSTALLED_TORCH, "PyTorch is not installed")
class TestDpmodelElectronicConfigurationBackend(unittest.TestCase):
    """Exercise dpmodel with backend weights but portable NumPy constants."""

    def test_econf_input_follows_torch_weights(self) -> None:
        type_embedding = TypeEmbedNetDP(
            ntypes=2,
            neuron=[4, 4],
            precision="float64",
            use_econf_tebd=True,
            type_map=["O", "H"],
            seed=20260717,
        )
        self.assertIsInstance(type_embedding.econf_tebd, np.ndarray)
        numpy_reference = TypeEmbedNetDP.deserialize(type_embedding.serialize())
        expected = numpy_reference()

        # Model converters can replace the trainable arrays without touching
        # portable constants. This reproduces that mixed-backend boundary
        # directly, without relying on a wrapper that eagerly converts both.
        for layer in type_embedding.embedding_net.layers:
            for name in ("w", "b", "idt"):
                value = getattr(layer, name)
                if isinstance(value, np.ndarray):
                    setattr(layer, name, torch.as_tensor(value))

        sample_weight = type_embedding.embedding_net[0]["w"]
        result = type_embedding()

        self.assertIsInstance(result, torch.Tensor)
        self.assertEqual(result.dtype, sample_weight.dtype)
        self.assertEqual(result.device, sample_weight.device)
        np.testing.assert_allclose(result.detach().cpu().numpy(), expected)

        # change_type_map intentionally regenerates the portable NumPy table;
        # call-time conversion must continue to follow the existing weights.
        new_type_map = ["C", "H", "O"]
        numpy_reference.change_type_map(new_type_map)
        type_embedding.change_type_map(new_type_map)
        remapped_result = type_embedding()

        self.assertIsInstance(type_embedding.econf_tebd, np.ndarray)
        self.assertIsInstance(remapped_result, torch.Tensor)
        self.assertEqual(remapped_result.dtype, sample_weight.dtype)
        self.assertEqual(remapped_result.device, sample_weight.device)
        np.testing.assert_allclose(
            remapped_result.detach().cpu().numpy(), numpy_reference()
        )


@pytest.mark.parametrize(
    "embedding",
    [
        pytest.param(TypeEmbedNetDP, id="numpy", marks=pytest.mark.cpu_ci),
        pytest.param(
            TypeEmbedNetTorch,
            id="torch",
            marks=pytest.mark.skipif(not INSTALLED_TORCH, reason="PyTorch is absent"),
        ),
    ],
)
@pytest.mark.parametrize(
    ("old_size", "new_size", "hidden", "activation", "electronic"),
    [
        # A one-hot input adds a residual when the layer width is N or 2N.
        (4, 4, [4], "Linear", False),
        (2, 4, [4, 8], "Linear", False),
        (4, 2, [4], "Linear", False),
        (3, 4, [4], "Linear", False),
        (4, 3, [4, 8], "Linear", False),
        (3, 5, [4, 8], "tanh", False),
        # Electronic input width is independent of the type count.
        (3, 3, [4], "tanh", True),
        (2, 4, [4, 8], "tanh", True),
        (4, 2, [4], "Linear", True),
    ],
)
def test_change_type_map(
    embedding: type[TypeEmbedNetDP],
    old_size: int,
    new_size: int,
    hidden: list[int],
    activation: str,
    electronic: bool,
) -> None:
    """All retained elements keep their embeddings through a type-map change."""
    elements = ["O", "H", "C", "N", "Fe"]
    initial = elements[:old_size]
    updated = elements[:new_size][::-1]
    model = embedding(
        ntypes=old_size,
        type_map=initial,
        neuron=hidden,
        activation_function=activation,
        use_econf_tebd=electronic,
        seed=GLOBAL_SEED,
    )
    expected = to_numpy_array(model())
    model.change_type_map(updated)
    actual = to_numpy_array(model())
    assert actual.shape == (new_size, hidden[-1])
    for index, element in enumerate(initial):
        if element in updated:
            np.testing.assert_allclose(actual[updated.index(element)], expected[index])
