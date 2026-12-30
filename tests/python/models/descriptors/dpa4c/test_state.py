# SPDX-License-Identifier: LGPL-3.0-or-later
"""Structural validation, descriptor parameters and versioned state."""

from typing import (
    Any,
)

import pytest
import torch

from deepmd.dpmodel.descriptor.dpa4c import (
    DescrptDPA4C,
)
from deepmd.execution.descriptors.dpa4c import DescrptDPA4C as TensorDescriptor
from deepmd.execution.runtime import (
    env,
)

from .support import (
    evaluate,
)
from .tensors import (
    tensor_cluster,
    tensor_descriptor,
)


@pytest.mark.cpu_ci
@pytest.mark.parametrize(
    ("config", "error"),
    [
        ({"rcut": 0.0}, ValueError),
        ({"ntypes": 0}, ValueError),
        ({"type_map": ["O", "H"]}, ValueError),
        ({"n_radial": 0}, ValueError),
        ({"channels": 15}, ValueError),
        ({"channels": 256}, ValueError),
        ({"channels": 32.0}, TypeError),
        ({"lmax": 1}, ValueError),
        ({"lmax": 5}, ValueError),
        ({"lmax": 2.0}, TypeError),
        # `bool` is an `int` subclass, so the guards reject it explicitly.
        ({"channels": True}, TypeError),
        ({"radial_modes": True}, ValueError),
        ({"radial_modes": -1}, ValueError),
        ({"spin": {}}, NotImplementedError),
        ({"contact_clamp": 0.75}, ValueError),
        ({"contact_clamp": 1.0, "type_map": ["H"]}, ValueError),
        ({"contact_clamp": 0.0, "type_map": ["H"]}, ValueError),
    ],
)
def test_configuration_boundaries(
    config: dict[str, Any],
    error: type[Exception],
) -> None:
    with pytest.raises(error):
        DescrptDPA4C(**{"rcut": 3.0, "ntypes": 1, **config})


@pytest.mark.cpu_ci
def test_degree_channels_cannot_exceed_scalar_width() -> None:
    with pytest.raises(ValueError, match="must not exceed"):
        DescrptDPA4C(
            rcut=6.0, ntypes=2, degree_channels=[8, 12, 4], precision="float64"
        )


@pytest.mark.cpu_ci
def test_virtual_atom_spin_scheme_is_refused() -> None:
    """DPA4C accepts native magnetic moments but not virtual spin sites."""
    from deepmd.config.factory import (
        get_model,
    )

    with pytest.raises(ValueError, match=r"require a native spin model.*deepspin"):
        get_model(
            {
                "type_map": ["Ni", "O"],
                "spin": {"use_spin": [True, False]},
                "descriptor": {
                    "type": "dpa4c",
                    "rcut": 4.0,
                    "channels": 8,
                    "lmax": 2,
                    "n_radial": 4,
                    "seed": 1,
                },
                "fitting_net": {"neuron": [8, 8], "seed": 1},
            }
        )


def test_serialization_preserves_parameters() -> None:
    descriptor = tensor_descriptor()
    restored = TensorDescriptor.deserialize(descriptor.serialize()).to(env.DEVICE)
    original_parameters = dict(descriptor.named_parameters())
    restored_parameters = dict(restored.named_parameters())
    assert original_parameters.keys() == restored_parameters.keys()
    for name in original_parameters:
        torch.testing.assert_close(
            restored_parameters[name],
            original_parameters[name],
        )


def test_state_dict_of_version_3_2_loads() -> None:
    """A checkpoint holding the gather tables of DeePMD-kit 3.2 loads strictly."""
    descriptor = tensor_descriptor()
    state = descriptor.state_dict()
    width = 32
    state["angular_channel_index"] = torch.arange(width)
    state["angular_harmonic_index"] = torch.arange(width)
    restored = tensor_descriptor(seed=42)
    cluster = tensor_cluster()
    reference = evaluate(descriptor, *cluster)
    assert not torch.allclose(evaluate(restored, *cluster), reference)
    restored.load_state_dict(state)
    torch.testing.assert_close(
        evaluate(restored, *cluster),
        reference,
    )
    state["unknown"] = torch.zeros(1)
    with pytest.raises(RuntimeError, match="unknown"):
        restored.load_state_dict(state)


def test_deserialization_preserves_version_one_raw_radial_basis() -> None:
    descriptor = tensor_descriptor()
    data = descriptor.serialize()
    radial_basis = data["radial_basis"]
    radial_basis["@version"] = 1
    radial_basis["config"]["exponent"] = 5
    radial_basis["config"]["apply_envelope"] = False
    restored = TensorDescriptor.deserialize(data).to(env.DEVICE)

    assert restored.radial_basis.envelope is None
    cluster = tensor_cluster()
    torch.testing.assert_close(
        evaluate(restored, *cluster),
        evaluate(descriptor, *cluster),
    )
