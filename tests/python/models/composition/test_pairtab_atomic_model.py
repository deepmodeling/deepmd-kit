# SPDX-License-Identifier: LGPL-3.0-or-later
from pathlib import (
    Path,
)

import numpy as np
import pytest

from deepmd.dpmodel.atomic_model.pairtab_atomic_model import (
    PairTabAtomicModel,
)
from deepmd.dpmodel.neighbor.graph import (
    build_bounded_graph,
    build_neighbor_graph,
)

from ....cases.paths import (
    EXAMPLES,
)
from .terms import (
    TABLE,
)


@pytest.fixture
def model(tmp_path: Path) -> PairTabAtomicModel:
    path = tmp_path / "pairs.txt"
    np.savetxt(path, TABLE)
    return PairTabAtomicModel(str(path), rcut=0.02, sel=2, type_map=["H", "O"])


def test_pair_energies_and_reload(model: PairTabAtomicModel) -> None:
    extended_coord = np.array(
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
    extended_atype = np.array([[0, 1, 0, 1], [0, 0, 1, 1]])

    # nframes=2, nloc=2, nnei=2
    nlist = np.array([[[1, 2], [0, 2]], [[1, 2], [0, 3]]])

    inputs = extended_coord, extended_atype, nlist
    expected = np.array([[[1.2000], [1.3614]], [[1.2000], [0.4000]]])
    np.testing.assert_allclose(
        model.forward_atomic(*inputs)["energy"], expected, rtol=1e-4, atol=1e-4
    )

    nlist[0, 0, 1] = -1
    expected[0, 0] = 0.8
    masked = model.forward_atomic(*inputs)["energy"]
    np.testing.assert_allclose(masked, expected, rtol=1e-4, atol=1e-4)
    restored = PairTabAtomicModel.deserialize(model.serialize())
    np.testing.assert_allclose(restored.tab_data, model.tab_data)
    np.testing.assert_allclose(restored.tab_info, model.tab_info)
    np.testing.assert_allclose(
        restored.forward_atomic(*inputs)["energy"], masked, rtol=1e-4, atol=1e-4
    )


def test_periodic_graph(model: PairTabAtomicModel) -> None:
    """An excluded closer pair displaces one image from the selection."""
    model.reinit_pair_exclude([(0, 0)])
    atype = np.array([[0, 1, -1], [0, 1, 0]])
    coord = np.zeros((2, 3, 3))
    coord[:, :, 0] = [0.0, 0.01, 0.005]
    box = np.tile(np.diag([0.025, 0.1, 0.1]), (2, 1, 1))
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
    np.testing.assert_allclose(result["energy"][:, 0], [1.3, 1.3, 0.0, 0.8, 1.8, 1.0])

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
    example = EXAMPLES / "training" / "zbl" / "H2O_tab_potential.txt"
    PairTabAtomicModel(str(example), rcut=6.0, sel=1, type_map=["O", "H"])
    assert "does not decay to zero at rcut" not in caplog.text

    path = tmp_path / "pairs.txt"
    coord = np.zeros((3, 2, 3))
    atype = np.zeros((3, 2), dtype=np.int64)
    neighbors = np.tile([[[1], [0]]], (3, 1, 1))
    for start, middle, end in ((1.28, 2.56, 3.84), (0.2, 0.55, 0.9)):
        np.savetxt(path, [[start, 2.0], [middle, 1.0], [end, 0.75]])
        table = PairTabAtomicModel(str(path), rcut=end, sel=1, type_map=["H"])
        assert "does not decay to zero at rcut" in caplog.text
        coord[:, 1, 0] = [middle, np.nextafter(end, -np.inf), end]
        energy = table.forward_atomic(coord, atype, neighbors)["energy"]
        np.testing.assert_allclose(
            energy.sum(axis=(1, 2)), [1.0, 0.75, 0.0], atol=1e-14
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
        coord = np.zeros((frames, 2, 3))
        coord[:, 1, 1] = distances
        atype = np.zeros((frames, 2), dtype=np.int64)
        neighbors = np.tile([[[1], [-1]]], (frames, 1, 1))
        energy = table.forward_atomic(coord, atype, neighbors)["energy"]
        np.testing.assert_allclose(energy[:, 0, 0], expected, rtol=1e-4, atol=1e-4)
        np.testing.assert_array_equal(energy[:, 1, 0], 0.0)
