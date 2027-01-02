# SPDX-License-Identifier: LGPL-3.0-or-later
from pathlib import (
    Path,
)

import numpy as np
import pytest
import torch

from deepmd.dpmodel.composition.terms.pairtab import (
    PairTabAtomicModel,
)
from deepmd.dpmodel.neighbor.local.dense import (
    build_bounded_graph,
)
from deepmd.execution.search.dense import (
    build_neighbor_graph,
)
from tests.cases.data.paths import (
    EXAMPLES,
)
from tests.python.models.composition.linear.terms import (
    TABLE,
)


@pytest.fixture
def model(tmp_path: Path) -> PairTabAtomicModel:
    path = tmp_path / "pairs.txt"
    np.savetxt(path, TABLE)
    return PairTabAtomicModel(str(path), rcut=0.02, sel=2, type_map=["H", "O"])


def test_pair_energies_and_reload(model: PairTabAtomicModel) -> None:
    extended_coord = model.tab_info.new_tensor(
        [
            [
                [0.01, 0.01, 0.01],
                [0.01, 0.02, 0.01],
                [0.01, 0.01, 0.02],
                [0.02, 0.01, 0.01],
            ],
            [
                [0.01, 0.01, 0.01],
                [0.01, 0.02, 0.01],
                [0.01, 0.01, 0.02],
                [0.05, 0.01, 0.01],
            ],
        ]
    )

    # nframes=2, nall=4
    extended_atype = torch.tensor(
        [[0, 1, 0, 1], [0, 0, 1, 1]], device=extended_coord.device
    )

    # nframes=2, nloc=2, nnei=2
    nlist = extended_atype.new_tensor([[[1, 2], [0, 2]], [[1, 2], [0, 3]]])

    inputs = extended_coord, extended_atype, nlist
    expected = extended_coord.new_tensor([[[1.2000], [1.3614]], [[1.2000], [0.4000]]])
    torch.testing.assert_close(
        model.forward_atomic(*inputs)["energy"], expected, rtol=1e-4, atol=1e-4
    )

    nlist[0, 0, 1] = -1
    expected[0, 0] = 0.8
    masked = model.forward_atomic(*inputs)["energy"]
    torch.testing.assert_close(masked, expected, rtol=1e-4, atol=1e-4)
    restored = PairTabAtomicModel.deserialize(model.serialize())
    torch.testing.assert_close(restored.tab_data, model.tab_data)
    torch.testing.assert_close(restored.tab_info, model.tab_info)
    torch.testing.assert_close(
        restored.forward_atomic(*inputs)["energy"], masked, rtol=1e-4, atol=1e-4
    )


def test_periodic_graph(model: PairTabAtomicModel) -> None:
    """An excluded closer pair displaces one image from the selection."""
    model.reinit_pair_exclude([(0, 0)])
    atype = torch.tensor([[0, 1, -1], [0, 1, 0]], device=model.tab_info.device)
    coord = model.tab_info.new_zeros((2, 3, 3))
    coord[:, :, 0] = coord.new_tensor([0.0, 0.01, 0.005])
    box = torch.diag(coord.new_tensor([0.025, 0.1, 0.1])).repeat(2, 1, 1)
    frames = coord, atype, box, model.get_rcut()
    graph = build_bounded_graph(
        *frames,
        limit=model.get_nsel(),
        edge_dtype=coord.dtype,
        pair_excl=model.pair_excl,
    )
    result = model.forward_common_atomic_graph(graph, atype.ravel())
    # Both H-O images at 0.01 and 0.015 contribute in the first frame.
    # The second frame selects the 0.005 H-H pair before excluding it.
    torch.testing.assert_close(
        result["energy"][:, 0],
        coord.new_tensor([1.3, 1.3, 0.0, 0.8, 1.8, 1.0]),
        rtol=1e-7,
        atol=0.0,
    )

    for incompatible in (
        build_neighbor_graph(*frames, pair_excl=model.pair_excl),
        build_bounded_graph(
            *frames, limit=1, edge_dtype=coord.dtype, pair_excl=model.pair_excl
        ),
    ):
        with pytest.raises(ValueError, match="mixed neighbor limit"):
            model.forward_common_atomic_graph(incompatible, atype.ravel())


def test_rounded_last_interval(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The last representable interior distance still uses the final polynomial."""
    # The example's exact zero endpoint maps to 5998.999999999999 grid steps.
    example = EXAMPLES / "training" / "water" / "H2O_tab_potential.txt"
    PairTabAtomicModel(str(example), rcut=6.0, sel=1, type_map=["O", "H"])
    assert "does not decay to zero at rcut" not in caplog.text

    path = tmp_path / "pairs.txt"
    for start, middle, end in ((1.28, 2.56, 3.84), (0.2, 0.55, 0.9)):
        np.savetxt(path, [[start, 2.0], [middle, 1.0], [end, 0.75]])
        table = PairTabAtomicModel(str(path), rcut=end, sel=1, type_map=["H"])
        assert "does not decay to zero at rcut" in caplog.text
        coord = table.tab_info.new_zeros((3, 2, 3))
        atype = torch.zeros((3, 2), dtype=torch.int64, device=coord.device)
        neighbors = atype.new_tensor([[[1], [0]]]).repeat(3, 1, 1)
        coord[:, 1, 0] = coord.new_tensor([middle, np.nextafter(end, -np.inf), end])
        energy = table.forward_atomic(coord, atype, neighbors)["energy"]
        torch.testing.assert_close(
            energy.sum(dim=(1, 2)),
            coord.new_tensor([1.0, 0.75, 0.0]),
            rtol=1e-7,
            atol=1e-14,
        )


def test_extrapolation_nonzero_rmax(tmp_path: Path) -> None:
    """The extrapolated tail contributes only strictly inside the cutoff."""
    path = tmp_path / "pairs.txt"
    np.savetxt(path, TABLE[:, :2])
    for cutoff, distances, expected in (
        (0.015, [0.010, 0.015, 0.020], [0.4, 0.0, 0.0]),
        (0.020, [0.015, 0.020, 0.021], [0.25, 0.0, 0.0]),
        (0.022, [0.015, 0.020, 0.021], [0.25, 0.125, 0.0922]),
        (0.025, [0.0216161, 0.025, 0.026], [0.0713, 0.0, 0.0]),
        (0.030, [0.025], [0.0]),
        # The last energy is 0.25 with slope -0.25. At the midpoint of
        # the two-interval tail, the Hermite basis weights are 1/2 and 1/8.
        (0.035, [0.025], [0.5 * (0.25 / 2 - 0.25 * 0.010 / 8)]),
        (0.036, [0.025], [0.0923]),
    ):
        table = PairTabAtomicModel(str(path), rcut=cutoff, sel=2, type_map=["S"])
        frames = len(distances)
        coord = table.tab_info.new_zeros((frames, 2, 3))
        coord[:, 1, 1] = coord.new_tensor(distances)
        atype = torch.zeros((frames, 2), dtype=torch.int64, device=coord.device)
        neighbors = atype.new_tensor([[[1], [-1]]]).repeat(frames, 1, 1)
        energy = table.forward_atomic(coord, atype, neighbors)["energy"]
        torch.testing.assert_close(
            energy[:, 0, 0], energy.new_tensor(expected), rtol=1e-4, atol=1e-4
        )
        assert not torch.count_nonzero(energy[:, 1, 0])
