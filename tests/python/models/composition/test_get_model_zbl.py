# SPDX-License-Identifier: LGPL-3.0-or-later
"""Tabulated ZBL switching with a portable checkpoint."""

from pathlib import (
    Path,
)
from shutil import (
    copyfile,
)

import torch

from deepmd.dpmodel.model import DPZBLModel as NumPyDPZBLModel
from deepmd.execution.bindings.factory import (
    get_model,
)
from deepmd.execution.bindings.state import (
    ModelState,
)

from ....cases.paths import (
    WATER_TABLE,
)
from ....cases.seed import (
    GLOBAL_SEED,
)


def test_zbl_checkpoint_without_source_table(tmp_path: Path) -> None:
    """The switch and all pair splines must survive removal of the input file."""
    table = tmp_path / "potential.txt"
    copyfile(WATER_TABLE, table)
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
            "sel": 1,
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
        "fitting_net": {
            "type": "ener",
            "neuron": [],
            "seed": GLOBAL_SEED,
        },
    }

    model = get_model(params).cpu().eval()
    assert model.atomic_model.smin_alpha == 0.37
    checkpoint = tmp_path / "model.pt"
    torch.save(ModelState(model, params).state_dict(), checkpoint)
    table.unlink()
    restored = get_model({"type": "frozen", "model_file": str(checkpoint)}).cpu()

    # Both the learned descriptor and the switch see one of two neighbors.
    coord = torch.tensor(
        [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.25, 0.0]]],
        dtype=torch.float64,
    )
    atype = torch.tensor([[0, 1, 2]])
    reference = NumPyDPZBLModel.deserialize(restored.serialize())
    expected = reference(coord.numpy(), atype.numpy())
    actual = model(coord, atype, do_atomic_virial=True)
    torch.testing.assert_close(
        restored(coord, atype, do_atomic_virial=True), actual, rtol=0, atol=0
    )
    torch.testing.assert_close(
        actual["atom_energy"],
        torch.from_numpy(expected["atom_energy"]),
        rtol=1e-10,
        atol=1e-10,
    )
