# SPDX-License-Identifier: LGPL-3.0-or-later
import unittest
from collections.abc import (
    Callable,
)
from typing import (
    Any,
)

import numpy as np

from deepmd.dpmodel.common import (
    to_numpy_array,
)
from deepmd.dpmodel.nn.type_embed import TypeEmbedNet as TypeEmbedNetDP

from .common import (
    INSTALLED_ARRAY_API_STRICT,
    INSTALLED_PT_EXPT,
    ArrayAPITest,
    parameterized_cases,
)

if INSTALLED_PT_EXPT:
    import torch

    from deepmd.pt_expt.nn.type_embed import TypeEmbedNet as TypeEmbedNetPTExpt
else:
    TypeEmbedNetPTExpt = None
if INSTALLED_ARRAY_API_STRICT:
    from ..array_api_strict.utils.type_embed import TypeEmbedNet as TypeEmbedNetStrict
else:
    TypeEmbedNetStrict = None


TYPE_EMBEDDING_CASE_FIELDS = (
    "resnet_dt",
    "precision",
    "padding",
    "use_econf_tebd",
    "use_tebd_bias",
)

TYPE_EMBEDDING_BASELINE_CASE = {
    "resnet_dt": True,
    "precision": "float64",
    "padding": True,
    "use_econf_tebd": True,
    "use_tebd_bias": True,
}


def type_embedding_case(**overrides: Any) -> tuple:
    unknown = set(overrides) - set(TYPE_EMBEDDING_CASE_FIELDS)
    if unknown:
        raise ValueError(f"Unknown type-embedding case fields: {sorted(unknown)}")
    case = TYPE_EMBEDDING_BASELINE_CASE | overrides
    return tuple(case[field] for field in TYPE_EMBEDDING_CASE_FIELDS)


TYPE_EMBEDDING_CURATED_CASES = (
    type_embedding_case(),
    type_embedding_case(resnet_dt=False),
    type_embedding_case(precision="float32"),
    type_embedding_case(padding=False),
    type_embedding_case(use_econf_tebd=False),
    type_embedding_case(use_tebd_bias=False),
    type_embedding_case(
        resnet_dt=False,
        precision="float32",
        padding=False,
        use_econf_tebd=False,
        use_tebd_bias=False,
    ),
)


@parameterized_cases(*TYPE_EMBEDDING_CURATED_CASES)
class TestTypeEmbedding(ArrayAPITest, unittest.TestCase):
    """Compare type embedding tables with and without electronic configurations."""

    @property
    def data(self) -> dict:
        (
            resnet_dt,
            precision,
            padding,
            use_econf_tebd,
            use_tebd_bias,
        ) = self.param
        return {
            "neuron": [2, 4, 4],
            "resnet_dt": resnet_dt,
            "precision": precision,
            "use_econf_tebd": use_econf_tebd,
            "use_tebd_bias": use_tebd_bias,
            "seed": 20240327,
        }

    dp_class = TypeEmbedNetDP
    pt_expt_class = TypeEmbedNetPTExpt
    array_api_strict_class = TypeEmbedNetStrict

    @property
    def additional_data(self) -> dict:
        _, _, padding, use_econf_tebd, _ = self.param
        return {
            "ntypes": 2,
            "padding": padding,
            "type_map": ["O", "H"] if use_econf_tebd else None,
        }

    def setUp(self) -> None:
        if self.data["precision"] == "float32":
            self.rtol = self.atol = 1e-4

    def evaluate(self, model: Any, asarray: Callable) -> np.ndarray:
        result = to_numpy_array(model())
        if self.additional_data["padding"]:
            np.testing.assert_array_equal(result[-1], 0.0)
        return result


@unittest.skipUnless(INSTALLED_PT_EXPT, "PyTorch is not installed")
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
