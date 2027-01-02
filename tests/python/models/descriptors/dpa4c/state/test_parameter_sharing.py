# SPDX-License-Identifier: LGPL-3.0-or-later
from typing import (
    Any,
)

import numpy as np
import pytest
import torch

from deepmd.dpmodel.descriptor.dpa4c.network.descriptor import (
    DescrptDPA4C,
)
from tests.cases.data.cluster import (
    five_atom_cluster,
)
from tests.python.models.descriptors.dpa4c.features.descriptor_inputs import (
    CONFIG,
    active_descriptor,
    evaluate,
    tensor_cluster,
)

SHARED_CONFIG = {
    **CONFIG,
    "type_map": ["O", "H"],
    "basis_type": "bessel",
    "radial_modes": 1,
    "trainable": True,
    "seed": 0,
}


@pytest.mark.cpu_ci
@pytest.mark.parametrize(
    "divergence",
    [
        {"rcut": 4.0},
        {"ntypes": 3, "type_map": ["O", "H", "C"]},
        {"channels": 16},
        {"lmax": 3},
        {"basis_type": "gaussian"},
        {"n_radial": 8},
        {"radial_modes": 2},
        {"trainable": False},
        {"type_map": ["H", "O"]},
        {"precision": "float32"},
    ],
)
def test_sharing_rejects_incompatible_structures(
    divergence: dict[str, Any],
) -> None:
    """Check each field that determines the interpretation of shared weights."""
    base = DescrptDPA4C(**SHARED_CONFIG)
    replica = DescrptDPA4C(**{**SHARED_CONFIG, "seed": 1, **divergence})
    with pytest.raises(ValueError, match="DPA4C sharing requires matching") as error:
        replica.share_params(base, 0)
    assert all(key in str(error.value) for key in divergence)


@pytest.mark.cpu_ci
def test_shared_replica_retains_the_task_prior() -> None:
    positions, site_types = five_atom_cluster()
    prior = np.array([[1.0], [-1.0], [0.0]])
    base = DescrptDPA4C(**SHARED_CONFIG, periodic_prior=prior)
    replica = DescrptDPA4C(**{**SHARED_CONFIG, "seed": 1}, periodic_prior=-prior)
    reference = evaluate(DescrptDPA4C(**SHARED_CONFIG, periodic_prior=-prior))
    original = evaluate(base)
    assert not torch.allclose(original, reference)
    replica.share_params(base, 0)
    assert torch.equal(evaluate(replica), reference)
    replica.change_type_map(["H", "O"])
    assert torch.equal(evaluate(replica, positions, 1 - site_types), reference)
    replica.change_type_map(["H"])
    assert torch.equal(evaluate(base), original)


def test_sharing_keeps_the_branch_local_exclusion_mask() -> None:
    """Shared weights preserve each task's excluded pairs and measured scales."""
    base = active_descriptor()
    replica = active_descriptor(exclude_types=[[0, 1]])
    coord, atype = tensor_cluster()
    sample = [{"coord": coord, "atype": atype}]
    base.compute_input_stats(sample)
    replica.compute_input_stats(sample)
    assert not torch.equal(replica.stddev, base.stddev)
    expected = evaluate(replica, coord, atype).detach()
    assert not torch.equal(expected, evaluate(base, coord, atype))
    replica.share_params(base, 0)
    for name, parameter in base.named_parameters():
        assert replica.get_parameter(name) is parameter
    replica.eval()
    assert base.readout.training
    torch.testing.assert_close(evaluate(replica, coord, atype), expected)


def test_shared_spin_reference_counts_real_atoms() -> None:
    """Pool squared moments over unequal samples without counting padding."""
    base = active_descriptor(use_spin=[True, False])
    replica = active_descriptor(use_spin=[True, False])
    coord, atype = tensor_cluster()
    base.compute_input_stats(
        [{"coord": coord, "atype": atype, "spin": torch.zeros_like(coord)}]
    )
    coord = torch.nn.functional.pad(coord.repeat(3, 1, 1), (0, 0, 1, 0))
    atype = torch.nn.functional.pad(atype.repeat(3, 1), (1, 0), value=-1)
    atype[1] = -1
    spin = torch.zeros_like(coord)
    spin[..., 2] = 3.0 * (atype == 0)
    spin[atype < 0] = 100.0
    replica.compute_input_stats([{"coord": coord, "atype": atype, "spin": spin}])
    torch.testing.assert_close(replica.mean, base.mean)
    torch.testing.assert_close(replica.stddev, base.stddev)
    # Two frames at half the sampling weight contribute the same number
    # of observations as the single frame with zero magnetic moments.
    replica.share_params(base, 0, model_prob=0.5)
    expected = base.mean.new_tensor([(9.0 / 2.0) ** 0.5, 1.0, 1.0])
    for descriptor in (base, replica):
        torch.testing.assert_close(descriptor.spin.spin_reference, expected)
