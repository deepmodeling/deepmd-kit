# SPDX-License-Identifier: LGPL-3.0-or-later
import torch

from deepmd.dpmodel.composition import (
    DPModel,
)
from deepmd.dpmodel.descriptor import (
    DescrptSeA,
)
from deepmd.dpmodel.fitting import (
    PropertyFittingNet,
)
from deepmd.execution.programs.graph import (
    forward_graph,
)


def test_padding_atoms_consistency() -> None:
    """The mean intensive property only includes real atoms in each frame."""
    coord = torch.tensor(
        [
            [[0, 0, 0], [0, 1, 0], [0, 0, 1]],
            [[1, 0, 1], [0, 1, 1], [1, 1, 0]],
        ],
        dtype=torch.float64,
    )
    atype = torch.tensor([[0, 0, 1], [1, 1, -1]])
    cell = (2.0 * torch.eye(3, dtype=torch.float64)).reshape(1, 9).repeat(2, 1)
    ds = DescrptSeA(2.2, 0.4, [16, 8], seed=1)
    ft = PropertyFittingNet(
        2, ds.get_dim_out(), mixed_types=ds.mixed_types(), intensive=True, seed=2
    )
    model = DPModel(ds, ft, type_map=["foo", "bar"]).cpu().eval()
    name = model.get_var_name()
    result = forward_graph(model, coord, atype, cell)
    for i, size in enumerate((3, 2)):
        single = forward_graph(
            model, coord[i : i + 1, :size], atype[i : i + 1, :size], cell[i : i + 1]
        )
        expected = single[f"atom_{name}"][0].mean(dim=0)
        torch.testing.assert_close(single[name][0], expected, atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(result[name][i], expected, atol=1e-12, rtol=1e-12)
