# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest
from collections.abc import (
    Callable,
)
from copy import (
    deepcopy,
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
from ...support.parameterized import (
    parameterized_cases,
)
from ...support.serialization import (
    INSTALLED_TORCH,
    PortableRecordTest,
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
            use_tebd_bias=True,
            resnet_dt=True,
            type_map=["O", "H"],
            seed=20260717,
        )
        self.assertIsInstance(type_embedding.econf_tebd, np.ndarray)
        numpy_reference = TypeEmbedNetDP.deserialize(type_embedding.serialize())
        expected = numpy_reference()

        # Model converters can replace the trainable arrays without touching
        # portable constants. This reproduces that mixed-backend boundary
        # directly, without relying on a wrapper that eagerly converts both.
        weights = []
        for layer in type_embedding.embedding_net.layers:
            for name in ("w", "b", "idt"):
                value = getattr(layer, name)
                if isinstance(value, np.ndarray):
                    weight = torch.tensor(value, requires_grad=True)
                    layer.set_weight(name, weight)
                    weights.append(weight)

        sample_weight = type_embedding.embedding_net[0].w
        result = type_embedding()

        self.assertIsInstance(result, torch.Tensor)
        self.assertEqual(result.dtype, sample_weight.dtype)
        self.assertEqual(result.device, sample_weight.device)
        np.testing.assert_allclose(result.detach().cpu().numpy(), expected)
        for gradient in torch.autograd.grad(result.sum(), weights):
            self.assertTrue(torch.isfinite(gradient).all())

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

    def test_bfloat16_econf_input(self) -> None:
        embedding = TypeEmbedNetDP(
            ntypes=2,
            neuron=[4],
            precision="bfloat16",
            use_econf_tebd=True,
            type_map=["O", "H"],
            seed=20260717,
        )
        layer = embedding.embedding_net[0]
        weight = torch.tensor(layer.w.astype(np.float32), dtype=torch.bfloat16)
        layer.set_weight("w", weight)
        expected = embedding()
        embedding.change_type_map(["H", "O"])
        torch.testing.assert_close(embedding(), expected.flip(0))
        self.assertEqual(expected.dtype, torch.bfloat16)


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
    ("old_size", "new_size", "hidden", "activation", "electronic", "resnet_dt"),
    [
        # A one-hot input adds a residual when the layer width is N or 2N.
        (4, 4, [4], "linear", False, False),
        (2, 2, [4], "linear", False, True),
        (2, 4, [4, 8], "linear", False, False),
        (4, 2, [4], "linear", False, False),
        (3, 4, [4], "linear", False, True),
        (4, 3, [4, 8], "linear", False, True),
        (3, 5, [4, 8], "tanh", False, False),
        # Electronic input width is independent of the type count.
        (3, 3, [4], "tanh", True, False),
        (2, 4, [4, 8], "tanh", True, False),
        (4, 2, [4], "linear", True, False),
    ],
)
def test_change_type_map(
    embedding: type[TypeEmbedNetDP],
    old_size: int,
    new_size: int,
    hidden: list[int],
    activation: str,
    electronic: bool,
    resnet_dt: bool,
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
        resnet_dt=resnet_dt,
        use_tebd_bias=True,
        use_econf_tebd=electronic,
        seed=GLOBAL_SEED,
    )
    expected = to_numpy_array(model())
    width = model.serialize()["embedding"]["in_dim"] if electronic else new_size
    model.change_type_map(updated)
    assert model.serialize()["embedding"]["in_dim"] == width
    actual = to_numpy_array(model())
    if not electronic:
        has_step = resnet_dt and hidden[0] in (new_size, 2 * new_size)
        assert (model.embedding_net[0].idt is not None) == has_step
    assert actual.shape == (new_size, hidden[-1])
    for index, element in enumerate(initial):
        if element in updated:
            np.testing.assert_allclose(actual[updated.index(element)], expected[index])


def test_zero_timestep_preserves_the_original_type_map() -> None:
    """A zero residual scale cannot absorb a change of one-hot skip rows."""
    model = TypeEmbedNetDP(
        ntypes=2,
        type_map=["O", "H"],
        neuron=[4],
        activation_function="linear",
        resnet_dt=True,
        seed=GLOBAL_SEED,
    )
    model.embedding_net[0].idt[0] = 0.0
    original = deepcopy(model.serialize())
    with pytest.raises(ValueError, match="zero timestep"):
        model.change_type_map(["H", "O"])
    np.testing.assert_equal(model.serialize(), original)


def test_type_extension_follows_initialization_seed() -> None:
    def extend(seed: int) -> np.ndarray:
        model = TypeEmbedNetDP(ntypes=2, type_map=["O", "H"], neuron=[7], seed=seed)
        model = TypeEmbedNetDP.deserialize(model.serialize())
        model.change_type_map(["O", "H", "C"])
        return model.embedding_net[0].w[2]

    np.testing.assert_array_equal(extend(17), extend(17))
    assert not np.array_equal(extend(17), extend(18))
