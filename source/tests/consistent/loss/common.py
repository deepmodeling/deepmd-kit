# SPDX-License-Identifier: LGPL-3.0-or-later
"""Check loss records, array semantics and directional derivatives."""

from collections.abc import (
    Callable,
)
from typing import (
    Any,
)

import numpy as np
from dargs import (
    Argument,
)

from deepmd.dpmodel.common import (
    to_numpy_array,
)

from ..common import (
    INSTALLED_ARRAY_API_STRICT,
    INSTALLED_PT_EXPT,
)

if INSTALLED_ARRAY_API_STRICT:
    import array_api_strict

if INSTALLED_PT_EXPT:
    from deepmd.pt_expt.runtime.tensor import (
        to_torch_tensor,
    )


class LossTest:
    """Validate serialized loss settings and the gradients used by training."""

    mae = False

    def _loss(self) -> Any:
        schema = self.args
        if isinstance(schema, list):
            schema = Argument("arg", dict, sub_fields=schema)
        data = schema.normalize_value(self.data, trim_pattern="_*")
        schema.check_value(data, strict=True)
        return self.dp_class(**data, **self.additional_data)

    def _evaluate(self, loss: Any, predict: dict, label: dict) -> dict:
        value, metrics = loss(
            self.learning_rate, self.natoms, predict, label, mae=self.mae
        )
        return {"loss": value, **metrics}

    def _check_outputs(self, predict: dict, convert: Callable) -> dict:
        loss = self._loss()
        record = loss.serialize()
        restored = self.dp_class.deserialize(record)
        np.testing.assert_equal(record, restored.serialize())
        expected = self._evaluate(loss, self.predict, self.label)
        label = {key: convert(value) for key, value in self.label.items()}
        actual = self._evaluate(restored, predict, label)
        self.assertEqual(actual.keys(), expected.keys())
        for key in expected:
            np.testing.assert_allclose(
                to_numpy_array(actual[key]),
                expected[key],
                rtol=1e-10,
                atol=1e-10,
                err_msg=key,
            )
        return actual

    def test_numpy_round_trip(self) -> None:
        self._check_outputs(self.predict, np.asarray)

    if INSTALLED_ARRAY_API_STRICT:

        def test_array_api(self) -> None:
            predict = {k: array_api_strict.asarray(v) for k, v in self.predict.items()}
            self._check_outputs(predict, array_api_strict.asarray)

    if INSTALLED_PT_EXPT:

        def test_torch_gradient(self) -> None:
            """Compare a gradient projection with a NumPy directional difference."""
            rng = np.random.default_rng(456)
            predict = {k: to_torch_tensor(v) for k, v in self.predict.items()}
            direction = {}
            for key, value in predict.items():
                if value.is_floating_point():
                    value.requires_grad_(True)
                    direction[key] = rng.normal(size=self.predict[key].shape)
            result = self._check_outputs(predict, to_torch_tensor)
            result["loss"].backward()
            derivative = sum(
                np.sum(to_numpy_array(predict[k].grad) * d)
                for k, d in direction.items()
                if predict[k].grad is not None
            )
            loss = self._loss()

            def evaluate(step: float) -> float:
                displaced = self.predict.copy()
                for key, delta in direction.items():
                    displaced[key] = self.predict[key] + step * delta
                return float(self._evaluate(loss, displaced, self.label)["loss"])

            eps = 1e-6
            expected = (evaluate(eps) - evaluate(-eps)) / (2.0 * eps)
            np.testing.assert_allclose(derivative, expected, rtol=1e-5, atol=1e-6)
