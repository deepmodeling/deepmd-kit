# SPDX-License-Identifier: LGPL-3.0-or-later
import numpy as np

from deepmd.dpmodel.descriptor.se_e2_a import (
    DescrptSeA,
)
from deepmd.dpmodel.fitting import (
    PropertyFittingNet,
)
from deepmd.dpmodel.model.dp_model import (
    DPModel,
)


def test_padding_atoms_consistency() -> None:
    """The mean intensive property only includes real atoms in each frame."""
    coord = np.array(
        [
            [[0, 0, 0], [0, 1, 0], [0, 0, 1]],
            [[1, 0, 1], [0, 1, 1], [1, 1, 0]],
        ],
        dtype=np.float64,
    )
    atype = np.array([[0, 0, 1], [1, 1, -1]])
    cell = np.tile(2.0 * np.eye(3).reshape(1, 9), (2, 1))
    ds = DescrptSeA(2.2, 0.4, [16, 8], seed=1)
    ft = PropertyFittingNet(
        2, ds.get_dim_out(), mixed_types=ds.mixed_types(), intensive=True, seed=2
    )
    model = DPModel(ds, ft, type_map=["foo", "bar"])
    name = model.get_var_name()
    result = model.call(coord, atype, cell)
    for i, size in enumerate((3, 2)):
        single = model.call(
            coord[i : i + 1, :size], atype[i : i + 1, :size], cell[i : i + 1]
        )
        expected = single[f"atom_{name}"][0].mean(axis=0)
        np.testing.assert_allclose(single[name][0], expected, atol=1e-12)
        np.testing.assert_allclose(result[name][i], expected, atol=1e-12)
