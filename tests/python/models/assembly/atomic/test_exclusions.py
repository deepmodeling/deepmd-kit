# SPDX-License-Identifier: LGPL-3.0-or-later
"""Type counts, exclusions and real-site masks of a learned atomic model."""

import numpy as np
import pytest
import torch

from deepmd.dpmodel.composition.evaluation.selection import (
    EnergyModel,
)
from deepmd.dpmodel.composition.terms.learned import (
    DPAtomicModel,
)
from deepmd.dpmodel.descriptor.se.se_a import (
    DescrptSeA,
)
from deepmd.dpmodel.fitting.heads.energy import (
    EnergyFittingNet,
)
from deepmd.execution.geometry.frames import (
    forward_graph,
)
from deepmd.tensors.transfer import (
    to_torch_tensor,
)
from tests.cases.data.graphs import (
    FixedNeighbors,
)
from tests.cases.data.neighbor_lists import (
    TestCaseSingleFrameWithNlist,
    _permuted_frames,
)


class TestCaseSingleFrameWithNlistWithVirtual:
    def setUp(self) -> None:
        coord = np.array(
            [[0, 0, 0], [0, 0, 0], [0, 1, 0], [0, 0, 1], [0, -2, 0]],
            dtype=np.float64,
        )
        atype = np.array([0, -1, 0, 1, 0])
        nlist = np.array(
            [
                [2, 4, -1, -1, -1, 3, -1],
                [-1, -1, -1, -1, -1, -1, -1],
                [0, -1, -1, -1, -1, 3, -1],
                [0, 2, -1, -1, -1, -1, -1],
            ]
        )
        perm = np.array([3, 0, 1, 2, 4], dtype=np.int32)
        self.coord_ext, self.atype_ext, self.nlist = _permuted_frames(
            coord, atype, nlist, perm
        )


@pytest.fixture
def atomic() -> DPAtomicModel:
    descriptor = DescrptSeA(2.2, 0.4, [5, 2], seed=1)
    fitting = EnergyFittingNet(
        2, descriptor.get_dim_out(), mixed_types=descriptor.mixed_types(), seed=2
    )
    return DPAtomicModel(descriptor, fitting, type_map=["O", "H"])


def test_output_and_capabilities(atomic: DPAtomicModel) -> None:
    outputs = atomic.atomic_output_def()
    assert list(outputs) == ["energy", "mask"]
    mask = outputs["mask"]
    assert mask.shape == [1]
    assert not mask.reducible
    assert not mask.r_differentiable
    assert not mask.c_differentiable
    assert not atomic.supports_native_spin()
    assert not atomic.supports_charge_spin


def test_unnamed_descriptor_type_count(atomic: DPAtomicModel) -> None:
    for sel in ([4], [4, 4, 4]):
        descriptor = DescrptSeA(2.2, 0.4, sel, seed=1)
        with pytest.raises(ValueError, match="descriptor types"):
            DPAtomicModel(descriptor, atomic.fitting_net, ["O", "H"])


def test_exclusions_survive_roundtrip(atomic: DPAtomicModel) -> None:
    """Excluding O-H edges and H centers leaves just the isolated O pair."""
    model = EnergyModel(atomic_model_=atomic)
    coord = atomic.out_bias.new_tensor([[[0, 0, 0], [0, 1, 0], [0, 0, 1]]])
    types = torch.tensor([[0, 0, 1]], device=coord.device)
    pair = forward_graph(model, coord[:, :2], types[:, :2])["atom_energy"]
    full = forward_graph(model, coord, types)["atom_energy"]
    assert not torch.allclose(full[:, :2], pair)

    atomic.reinit_atom_exclude([1])
    atomic.reinit_pair_exclude([(0, 1)])
    restored = DPAtomicModel.deserialize(atomic.serialize())
    for component in (atomic, restored):
        result = forward_graph(EnergyModel(atomic_model_=component), coord, types)
        torch.testing.assert_close(result["mask"], (types == 0).to(result["mask"]))
        torch.testing.assert_close(result["atom_energy"][:, :2], pair)
        assert not result["atom_energy"][:, 2].count_nonzero()


def test_padding_preserves_real_sites_and_image_owners(atomic: DPAtomicModel) -> None:
    """Padding interrupts the real sites at different positions in each frame."""
    model = EnergyModel(atomic_model_=atomic)
    case = TestCaseSingleFrameWithNlist()
    case.setUp()
    padded = TestCaseSingleFrameWithNlistWithVirtual()
    padded.setUp()

    def evaluate(
        frames: TestCaseSingleFrameWithNlist | TestCaseSingleFrameWithNlistWithVirtual,
        owners: np.ndarray,
    ) -> dict[str, torch.Tensor]:
        positions = frames.coord_ext.reshape(*frames.atype_ext.shape, 3)
        neighbors = FixedNeighbors(positions, frames.atype_ext, frames.nlist, owners)
        width = frames.nlist.shape[1]
        return forward_graph(
            model,
            to_torch_tensor(positions[:, :width]),
            to_torch_tensor(frames.atype_ext[:, :width]),
            neighbor_list=neighbors,
        )

    reference = evaluate(case, case.mapping)
    # The last image belongs to the first oxygen in each permutation.
    owners = np.array([[0, 1, 2, 3, 0], [0, 1, 2, 3, 1]])
    result = evaluate(padded, owners)
    real = to_torch_tensor(padded.atype_ext[:, :-1]) >= 0
    torch.testing.assert_close(result["mask"], real.to(result["mask"]))
    for key in ("atom_energy", "force"):
        torch.testing.assert_close(result[key][real], reference[key].flatten(0, 1))
        assert not result[key][~real].count_nonzero()
