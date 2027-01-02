# SPDX-License-Identifier: LGPL-3.0-or-later
"""Tabulated ZBL switching with a portable checkpoint."""

from pathlib import (
    Path,
)
from shutil import (
    copyfile,
)

import numpy as np
import torch

from deepmd.checkpoint import (
    read,
)
from deepmd.dpmodel import (
    build,
)
from deepmd.dpmodel.assembly.tasks import (
    TaskModels,
)
from deepmd.dpmodel.composition.evaluation.selection import (
    EnergyModel,
)
from deepmd.execution.geometry.frames import (
    forward_graph,
)
from tests.cases.data.paths import (
    SYNTHETIC_THREE_TYPE_TABLE,
)
from tests.cases.data.seed import (
    GLOBAL_SEED,
)


def test_zbl_checkpoint_without_source_table(tmp_path: Path) -> None:
    """The switch and all pair splines must survive removal of the input file."""
    table = tmp_path / "potential.txt"
    copyfile(SYNTHETIC_THREE_TYPE_TABLE, table)
    params = {
        "type_map": ["O", "H", "B"],
        "use_srtab": str(table),
        "smin_alpha": 0.37,
        "sw_rmin": 0.2,
        "sw_rmax": 4.0,
        "descriptor": {
            "type": "dpa1",
            "rcut_smth": 0.5,
            "rcut": 4.0,
            "sel": 2,
            "neuron": [3, 6],
            "axis_neuron": 2,
            "attn": 4,
            "attn_layer": 2,
            "attn_dotr": True,
            "attn_mask": False,
            "activation_function": "tanh",
            "set_davg_zero": True,
            "type_one_side": True,
            "seed": GLOBAL_SEED,
        },
        "preset_out_bias": {"energy": [-1.0, -2.0, -3.0]},
        "fitting_net": {
            "vacuum_ref": True,
            "type": "ener",
            "neuron": [],
            "seed": GLOBAL_SEED,
        },
    }

    model = build(params).cpu().eval()
    model.atomic_model.change_out_bias(
        [], bias_adjust_mode="set-by-statistic", observed_type=params["type_map"]
    )
    checkpoint = tmp_path / "model.pt"
    torch.save(TaskModels(model, params).state_dict(), checkpoint)
    table.unlink()
    restored = read(checkpoint).restore().eval()
    restored.cpu()

    pair = restored.atomic_model.models[1]
    assert pair.get_rcut() == 4.0
    assert pair.get_sel() == [2]
    assert restored.atomic_model.smin_alpha == 0.37
    for name in ("tab_info", "tab_data"):
        torch.testing.assert_close(
            getattr(pair, name),
            getattr(model.atomic_model.models[1], name),
            rtol=0,
            atol=0,
        )

    # Two unequal active distances make the switch sensitive to smin_alpha.
    # The final atom has no neighbors and contributes its preset exactly.
    coord = torch.tensor(
        [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.25, 0.0], [6.0, 0.0, 0.0]]],
        dtype=torch.float64,
    )
    atype = torch.tensor([[0, 1, 2, 1]])
    actual = forward_graph(model, coord, atype, do_atomic_virial=True)
    # Each of the three interacting centers has two neighbors. Compute their
    # switching factors directly from the pair distances in the open frame.
    learned, tabulated = (
        forward_graph(EnergyModel(atomic_model_=child).eval(), coord, atype)[
            "atom_energy"
        ][0, :, 0]
        for child in restored.atomic_model.models
    )
    diagonal = np.hypot(1.0, 1.25)
    distances = np.array([[1.0, 1.25], [1.0, diagonal], [1.25, diagonal]])
    sigma = np.average(distances, weights=np.exp(-distances / 0.37), axis=1)
    u = (sigma - 0.2) / 3.8
    fraction = torch.from_numpy(u**3 * (10 - 15 * u + 6 * u**2))
    expected = fraction * learned[:3] + (1 - fraction) * tabulated[:3]
    expected += expected.new_tensor([-1.0, -2.0, -3.0])
    torch.testing.assert_close(
        actual["atom_energy"][0, :3, 0], expected, rtol=1e-10, atol=1e-10
    )
    assert actual["atom_energy"][0, -1, 0].item() == -2.0
    torch.testing.assert_close(
        forward_graph(restored, coord, atype, do_atomic_virial=True),
        actual,
        rtol=0,
        atol=0,
    )
