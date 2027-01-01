# SPDX-License-Identifier: LGPL-3.0-or-later
"""DPA4 invariant-property models reuse the common JAX model and fitting APIs."""

from pathlib import (
    Path,
)
from typing import (
    Any,
)

import numpy as np
import pytest
import torch

from deepmd.entrypoints.convert_backend import (
    convert_backend,
)
from deepmd.infer.deep_property import (
    DeepProperty,
)
from deepmd.jax.env import (
    jax,
    jnp,
    nnx,
)
from deepmd.jax.model.base_model import (
    BaseModel,
)
from deepmd.jax.model.model import (
    get_model,
)
from deepmd.jax.utils.serialization import (
    deserialize_to_file,
)

from .test_dpa4_model import (
    _reference,
    model_config,
)
from .test_dpa4_model_audit import (
    _assert_parameter_gradients,
    _graph_inputs,
    _inputs,
)


def _property_config(intensive: bool) -> dict[str, Any]:
    config = model_config()
    config["fitting_net"] = {
        "type": "property",
        "task_dim": 2,
        "property_name": "observables",
        "neuron": [0],
        "intensive": intensive,
        "precision": "float64",
        "seed": 17,
    }
    config["atom_exclude_types"] = [1]
    return config


def test_property_model_rejects_long_range() -> None:
    config = _property_config(False)
    config["long_range"] = {"type": "latent_charge"}
    with pytest.raises(NotImplementedError, match="long-range"):
        get_model(config)


@pytest.mark.parametrize("intensive", [False, True])
def test_property_reduction_gradients_and_padding(intensive: bool) -> None:
    config = _property_config(intensive)
    reference = _reference(config)
    model = BaseModel.deserialize(reference.serialize())
    assert (
        get_model(config).get_fitting_net().neuron == reference.get_fitting_net().neuron
    )
    coord, atype, _ = _inputs()
    expected = reference(torch.tensor(coord), torch.tensor(atype))
    expected["observables"].square().sum().backward()
    inputs = _graph_inputs(model, coord, atype)
    inputs["n_node"] = jnp.pad(inputs["n_node"], (0, 1))

    def loss(model: Any) -> tuple[jax.Array, dict[str, jax.Array]]:
        output = model.call_common_lower_graph(**inputs)
        return jnp.sum(output["observables_redu"] ** 2), output

    (value, output), gradients = nnx.jit(nnx.value_and_grad(loss, has_aux=True))(model)
    np.testing.assert_allclose(
        output["observables_redu"][:1],
        expected["observables"].detach().numpy(),
        rtol=2e-9,
        atol=2e-10,
    )
    np.testing.assert_array_equal(output["observables_redu"][1:], 0.0)
    np.testing.assert_allclose(
        output["observables"],
        expected["atom_observables"].detach().numpy().reshape(3, 2),
        rtol=2e-9,
        atol=2e-10,
    )
    np.testing.assert_allclose(
        value,
        expected["observables"].detach().square().sum().numpy(),
        rtol=2e-9,
        atol=2e-10,
    )
    assert all(np.isfinite(leaf).all() for leaf in jax.tree.leaves(gradients))
    assert any(np.linalg.norm(leaf) > 1e-8 for leaf in jax.tree.leaves(gradients))
    graph, _, constants = nnx.split(model, nnx.Param, ...)
    gradient_model = nnx.merge(graph, gradients, constants)
    _assert_parameter_gradients(reference, gradient_model, rtol=3e-8, atol=3e-10)


@pytest.mark.parametrize("suffix,intensive", [(".jax", True), (".hlo", False)])
def test_property_checkpoint_inference(
    tmp_path: Path, suffix: str, intensive: bool
) -> None:
    """Property reduction and atomic outputs survive export and backend conversion."""
    config = _property_config(intensive)
    reference = _reference(config)
    path = tmp_path / f"property{suffix}"
    deserialize_to_file(
        str(path), {"model": reference.serialize(), "model_def_script": config}
    )
    paths = [path]
    if suffix == ".jax":
        target = tmp_path / "restored.pt"
        convert_backend(INPUT=str(path), OUTPUT=str(target))
        paths.append(target)
    coord, atype, _ = _inputs()
    expected = reference(torch.tensor(coord), torch.tensor(atype))
    for artifact in paths:
        actual = DeepProperty(str(artifact), auto_batch_size=False).eval(
            coord, None, atype, atomic=True, mixed_type=True
        )
        for value, key in zip(actual, ("observables", "atom_observables"), strict=True):
            np.testing.assert_allclose(
                value, expected[key].detach().numpy(), rtol=2e-9, atol=2e-10
            )
