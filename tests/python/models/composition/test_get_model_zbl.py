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

from deepmd.dpmodel.model import DPZBLModel as NumPyDPZBLModel
from deepmd.execution.bindings.factory import (
    get_model,
)
from deepmd.execution.bindings.state import (
    ModelState,
)

from ....cases.paths import (
    SYNTHETIC_THREE_TYPE_TABLE,
)
from ....cases.seed import (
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

    model = get_model(params).cpu().eval()
    model.atomic_model.change_out_bias(
        [], bias_adjust_mode="set-by-statistic", observed_type=params["type_map"]
    )
    checkpoint = tmp_path / "model.pt"
    torch.save(ModelState(model, params).state_dict(), checkpoint)
    table.unlink()
    restored = get_model({"type": "frozen", "model_file": str(checkpoint)}).cpu()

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
    reference = NumPyDPZBLModel.deserialize(restored.serialize())
    expected = reference(coord.numpy(), atype.numpy())
    actual = model(coord, atype, do_atomic_virial=True)
    # The center sees two distances, so neither the nearest distance nor
    # their arithmetic mean yields the exponentially weighted switch.
    nlist = np.full((1, 4, 2), -1, dtype=np.int64)
    nlist[0, 0] = [1, 2]
    dp, tab = (
        term.forward_common_atomic(coord.numpy(), atype.numpy(), nlist)["energy"][
            0, 0, 0
        ]
        for term in reference.atomic_model.models
    )
    distances = np.array([1.0, 1.25])
    sigma = np.average(distances, weights=np.exp(-distances / 0.37))
    u = (sigma - 0.2) / 3.8
    fraction = u**3 * (10 - 15 * u + 6 * u**2)
    np.testing.assert_allclose(
        actual["atom_energy"][0, 0, 0].item(),
        fraction * dp + (1 - fraction) * tab - 1.0,
        rtol=1e-10,
        atol=1e-10,
    )
    assert actual["atom_energy"][0, -1, 0].item() == -2.0
    torch.testing.assert_close(
        restored(coord, atype, do_atomic_virial=True), actual, rtol=0, atol=0
    )
    torch.testing.assert_close(
        actual["atom_energy"],
        torch.from_numpy(expected["atom_energy"]),
        rtol=1e-10,
        atol=1e-10,
    )
