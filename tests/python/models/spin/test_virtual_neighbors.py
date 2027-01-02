# SPDX-License-Identifier: LGPL-3.0-or-later
"""Bounded neighborhoods of virtual spin sites."""

import numpy as np
import pytest
import torch

from deepmd.dpmodel import (
    build,
)
from deepmd.dpmodel.composition.evaluation.selection import (
    SpinModel,
)
from deepmd.execution.geometry.frames import (
    forward_graph,
)
from deepmd.tensors.transfer import (
    to_torch_tensor,
)
from deepmd.train.session.input import (
    normalize,
)

pytestmark = pytest.mark.cpu_ci


def _spin_dpa1_config() -> dict:
    return {
        "type": "standard",
        "type_map": ["Fe", "H"],
        "spin": {
            "use_spin": [True, False],
            "virtual_scale": [0.3],
        },
        "descriptor": {
            "type": "dpa1",
            "rcut": 4.0,
            "rcut_smth": 0.5,
            "sel": 3,
            "attn_layer": 0,
            "axis_neuron": 2,
            "neuron": [4, 8],
            "seed": 0,
        },
        "fitting_net": {
            "type": "ener",
            "neuron": [4, 4],
            "seed": 0,
        },
    }


def test_spin_hybrid_protection() -> None:
    model = _spin_dpa1_config()
    hybrid = {"type": "hybrid", "list": [model["descriptor"]]}
    model["descriptor"] = hybrid
    training = {"numb_steps": 1, "training_data": {"systems": "dataset"}}
    hybrid["env_protection"] = -1.5
    with pytest.raises(ValueError, match="env_protection"):
        build(model)
    hybrid["env_protection"] = 0.0
    explicit = normalize({"model": model, "training": training})["model"]
    assert build(explicit).get_descriptor().get_env_protection() == 0.0
    del hybrid["env_protection"]
    restart = normalize({"model": model, "training": training}, recorded=explicit)
    assert build(restart["model"]).get_descriptor().get_env_protection() == 0.0
    assert build(model).get_descriptor().get_env_protection() == 1e-6


@pytest.mark.usefixtures("deterministic_reductions")
def test_spin_neighbors_are_selected_before_exclusions() -> None:
    """An excluded site occupies a slot even when a farther site lies in range."""
    model = build(_spin_dpa1_config())
    atype = np.array([[0, 1, 0]])
    spin = np.zeros((1, 3, 3))
    spin[:, :, 1] = 1.0
    coord = np.zeros((3, 3, 3))
    # The center sees its partner at 0.3 and both sites of H at 0.4.
    # The excluded H partner must not free a slot for the second Fe.
    # Moving Fe inside 0.4 in the third frame makes its contribution visible.
    coord[:, 1, 0] = 0.4
    coord[:, 2, 0] = [1.2, 1.4, 0.35]
    inputs = {
        "coord": to_torch_tensor(coord),
        "atype": to_torch_tensor(np.tile(atype, (3, 1))),
        "spin": to_torch_tensor(np.tile(spin, (3, 1, 1))),
    }
    original = forward_graph(model, **inputs)
    energies = original["atom_energy"][:, 0]
    assert torch.equal(energies[0], energies[1])
    assert not torch.allclose(energies[0], energies[2])
    restored = SpinModel.deserialize(model.serialize())
    assert torch.equal(
        forward_graph(restored, **inputs)["atom_energy"], original["atom_energy"]
    )


def test_periodic_spin_statistics_follow_physical_images() -> None:
    """An excluded real image wins a tie against a displaced virtual image."""
    config = _spin_dpa1_config()
    config["spin"]["virtual_scale"] = [1.0]
    config["descriptor"].update(sel=2, rcut_smth=1.5, env_protection=1e-6)
    config["pair_exclude_types"] = [[0, 1]]
    model = build(config)
    delta = 2.0**-22
    coord = np.zeros((3, 3, 3))
    coord[:, :, 0] = [0.5, 7.5, 6.0]
    coord[:, 2, 0] += [0.0, delta, -delta]
    spin = np.zeros_like(coord)
    spin[:, 0, 1] = 0.25
    spin[:, 2, 0] = 3.5
    sample = {
        "coord": coord,
        "atype": np.tile([[0, 1, 0]], (3, 1)),
        "spin": spin,
        "box": np.tile(8.0 * np.eye(3), (3, 1, 1)),
    }
    # Fe at x=0.5 has its own partner at 0.25. The H image at -0.5 and
    # the second Fe partner at 1.5 compete for its remaining slot.
    reference = forward_graph(
        model, **{name: to_torch_tensor(v) for name, v in sample.items()}
    )
    center = reference["atom_energy"][:, 0]
    assert torch.equal(center[0], center[1])
    assert not torch.allclose(center[0], center[2])
    sample["natoms"] = np.tile([[3, 3, 2, 1]], (3, 1))
    energy = reference["energy"].detach().cpu().numpy()
    model.change_out_bias([{**sample, "energy": energy + 0.75, "find_energy": True}])
    # The minimum-norm solution of 2 b_Fe + b_H = 0.75 uses real atoms only.
    np.testing.assert_allclose(
        model.get_out_bias().cpu().ravel(), [0.3, 0.15, 0.0, 0.0]
    )

    sample["atom_energy"] = np.tile([[1.0, 2.0, 1.0]], (3, 1))
    sample["find_atom_energy"] = True
    model.compute_or_load_stat(lambda: [sample])
    np.testing.assert_array_equal(
        model.get_out_bias().cpu().ravel(), [1.0, 2.0, 0.0, 0.0]
    )
    # The other Fe sees only excluded H sites. All contributing distances
    # lie below the switching radius, so each radial value is 1 / (r + eps).
    radial = model.get_descriptor().se_atten.get_stats()["r_0"]
    assert radial.number == 12
    expected = 3 / (0.25 + 1e-6) + 1 / (1 - delta + 1e-6)
    np.testing.assert_allclose(radial.sum, expected)


def test_virtual_atom_spin_scheme_is_refused() -> None:
    """DPA4C accepts native magnetic moments but not virtual spin sites."""
    with pytest.raises(ValueError, match=r"require a native spin model.*deepspin"):
        build(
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
