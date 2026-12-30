# SPDX-License-Identifier: LGPL-3.0-or-later
import copy
import os

import pytest
import torch
from scipy.stats import (
    special_ortho_group,
)

from deepmd.pt.model.model import (
    get_model,
)
from deepmd.pt.utils import (
    env,
)

from ...seed import (
    GLOBAL_SEED,
)

CUR_DIR = os.path.dirname(__file__)

dtype = torch.float64

model_se_e2_a = {
    "type_map": ["O", "H", "B"],
    "descriptor": {
        "type": "se_e2_a",
        "sel": [46, 92, 4],
        "rcut_smth": 0.50,
        "rcut": 4.00,
        "neuron": [25, 50, 100],
        "resnet_dt": False,
        "axis_neuron": 16,
        "seed": 1,
    },
    "fitting_net": {
        "neuron": [24, 24, 24],
        "resnet_dt": True,
        "seed": 1,
    },
    "data_stat_nbatch": 20,
}

model_dos = {
    "type_map": ["O", "H", "B"],
    "descriptor": {
        "type": "se_e2_a",
        "sel": [46, 92, 4],
        "rcut_smth": 0.50,
        "rcut": 4.00,
        "neuron": [25, 50, 100],
        "resnet_dt": False,
        "axis_neuron": 16,
        "seed": 1,
    },
    "fitting_net": {
        "neuron": [24, 24, 24],
        "resnet_dt": True,
        "seed": 1,
        "type": "dos",
        "numb_dos": 250,
    },
    "data_stat_nbatch": 20,
}

model_zbl = {
    "type_map": ["O", "H", "B"],
    "use_srtab": f"{CUR_DIR}/water/data/zbl_tab_potential/H2O_tab_potential.txt",
    "smin_alpha": 0.1,
    "sw_rmin": 0.2,
    "sw_rmax": 4.0,
    "descriptor": {
        "type": "se_atten",
        "sel": 40,
        "rcut_smth": 0.5,
        "rcut": 4.0,
        "neuron": [25, 50, 100],
        "axis_neuron": 16,
        "attn": 64,
        "attn_layer": 2,
        "attn_dotr": True,
        "attn_mask": False,
        "activation_function": "tanh",
        "scaling_factor": 1.0,
        "normalize": False,
        "temperature": 1.0,
        "set_davg_zero": True,
        "type_one_side": True,
        "seed": 1,
    },
    "fitting_net": {
        "neuron": [24, 24, 24],
        "resnet_dt": True,
        "seed": 1,
    },
    "data_stat_nbatch": 20,
}


model_spin = {
    "type_map": ["O", "H", "B"],
    "descriptor": {
        "type": "se_e2_a",
        "sel": [46, 92, 4],
        "rcut_smth": 0.50,
        "rcut": 4.00,
        "neuron": [25, 50, 100],
        "resnet_dt": False,
        "axis_neuron": 16,
        "seed": 1,
    },
    "fitting_net": {
        "neuron": [24, 24, 24],
        "resnet_dt": True,
        "seed": 1,
    },
    "data_stat_nbatch": 20,
    "spin": {
        "use_spin": [True, False, False],
        "virtual_scale": [0.3140],
        "_comment": " that's all",
    },
}

model_dpa2 = {
    "type_map": ["O", "H", "B"],
    "descriptor": {
        "type": "dpa2",
        "repinit": {
            "rcut": 6.0,
            "rcut_smth": 2.0,
            "nsel": 100,
            "neuron": [2, 4, 8],
            "axis_neuron": 4,
            "activation_function": "tanh",
        },
        "repformer": {
            "rcut": 4.0,
            "rcut_smth": 0.5,
            "nsel": 40,
            "nlayers": 12,
            "g1_dim": 8,
            "g2_dim": 5,
            "attn2_hidden": 3,
            "attn2_nhead": 1,
            "attn1_hidden": 5,
            "attn1_nhead": 1,
            "axis_neuron": 4,
            "update_h2": False,
            "update_g1_has_conv": True,
            "update_g1_has_grrg": True,
            "update_g1_has_drrd": True,
            "update_g1_has_attn": True,
            "update_g2_has_g1g1": True,
            "update_g2_has_attn": True,
            "attn2_has_gate": True,
        },
        "seed": 1,
        "add_tebd_to_repinit_out": False,
    },
    "fitting_net": {
        "neuron": [24, 24],
        "resnet_dt": True,
        "seed": 1,
    },
}

model_dpa3 = {
    "type_map": ["O", "H", "B"],
    "descriptor": {
        "type": "dpa3",
        "repflow": {
            "n_dim": 20,
            "e_dim": 10,
            "a_dim": 8,
            "nlayers": 6,
            "e_rcut": 6.0,
            "e_rcut_smth": 3.0,
            "e_sel": 20,
            "a_rcut": 4.0,
            "a_rcut_smth": 2.0,
            "a_sel": 10,
            "axis_neuron": 4,
            "a_compress_rate": 1,
            "a_compress_e_rate": 2,
            "a_compress_use_split": True,
            "update_angle": True,
            "update_style": "res_residual",
            "update_residual": 0.1,
            "update_residual_init": "const",
            "smooth_edge_update": True,
        },
        "activation_function": "silut:10.0",
        "use_tebd_bias": False,
        "precision": "float32",
        "concat_output_tebd": False,
    },
    "fitting_net": {
        "neuron": [24, 24],
        "resnet_dt": True,
        "precision": "float32",
        "activation_function": "silut:10.0",
        "seed": 1,
    },
}

model_dpa2tebd = {
    "type_map": ["O", "H", "B"],
    "descriptor": {
        "type": "dpa2",
        "repinit": {
            "rcut": 6.0,
            "rcut_smth": 0.5,
            "nsel": 100,
            "neuron": [2, 4, 8],
            "axis_neuron": 4,
            "activation_function": "tanh",
            "three_body_sel": 40,
            "three_body_rcut": 4.0,
            "three_body_rcut_smth": 3.5,
            "use_three_body": True,
        },
        "repformer": {
            "rcut": 4.0,
            "rcut_smth": 0.5,
            "nsel": 40,
            "nlayers": 6,
            "g1_dim": 8,
            "g2_dim": 5,
            "attn2_hidden": 3,
            "attn2_nhead": 1,
            "attn1_hidden": 5,
            "attn1_nhead": 1,
            "axis_neuron": 4,
            "update_h2": False,
            "update_g1_has_conv": True,
            "update_g1_has_grrg": True,
            "update_g1_has_drrd": True,
            "update_g1_has_attn": False,
            "update_g2_has_g1g1": False,
            "update_g2_has_attn": True,
            "update_style": "res_residual",
            "update_residual": 0.01,
            "update_residual_init": "norm",
            "attn2_has_gate": True,
            "use_sqrt_nnei": True,
            "g1_out_conv": True,
            "g1_out_mlp": True,
        },
        "seed": 1,
        "add_tebd_to_repinit_out": False,
    },
    "fitting_net": {
        "neuron": [24, 24],
        "resnet_dt": True,
        "seed": 1,
    },
}

model_dpa1 = {
    "type_map": ["O", "H", "B"],
    "descriptor": {
        "type": "se_atten",
        "sel": 40,
        "rcut_smth": 0.5,
        "rcut": 4.0,
        "neuron": [25, 50, 100],
        "axis_neuron": 16,
        "attn": 64,
        "attn_layer": 2,
        "attn_dotr": True,
        "attn_mask": False,
        "activation_function": "tanh",
        "scaling_factor": 1.0,
        "normalize": False,
        "temperature": 1.0,
        "set_davg_zero": True,
        "type_one_side": True,
        "seed": 1,
    },
    "fitting_net": {
        "neuron": [24, 24, 24],
        "resnet_dt": True,
        "seed": 1,
    },
}


model_hybrid = {
    "type_map": ["O", "H", "B"],
    "descriptor": {
        "type": "hybrid",
        "list": [
            {
                "type": "se_atten",
                "sel": 120,
                "rcut_smth": 0.5,
                "rcut": 6.0,
                "neuron": [25, 50, 100],
                "axis_neuron": 16,
                "attn": 128,
                "attn_layer": 0,
                "attn_dotr": True,
                "attn_mask": False,
                "activation_function": "tanh",
                "scaling_factor": 1.0,
                "normalize": True,
                "temperature": 1.0,
                "seed": 1,
            },
            {
                "type": "dpa2",
                "repinit": {
                    "rcut": 6.0,
                    "rcut_smth": 2.0,
                    "nsel": 30,
                    "neuron": [2, 4, 8],
                    "axis_neuron": 4,
                    "activation_function": "tanh",
                },
                "repformer": {
                    "rcut": 4.0,
                    "rcut_smth": 0.5,
                    "nsel": 10,
                    "nlayers": 12,
                    "g1_dim": 8,
                    "g2_dim": 5,
                    "attn2_hidden": 3,
                    "attn2_nhead": 1,
                    "attn1_hidden": 5,
                    "attn1_nhead": 1,
                    "axis_neuron": 4,
                    "update_h2": False,
                    "update_g1_has_conv": True,
                    "update_g1_has_grrg": True,
                    "update_g1_has_drrd": True,
                    "update_g1_has_attn": True,
                    "update_g2_has_g1g1": True,
                    "update_g2_has_attn": True,
                    "attn2_has_gate": True,
                },
                "seed": 1,
                "add_tebd_to_repinit_out": False,
            },
        ],
    },
    "fitting_net": {
        "neuron": [240, 240, 240],
        "resnet_dt": True,
        "seed": 1,
        "_comment": " that's all",
    },
    "_comment": " that's all",
}

model_property = {
    "type_map": ["H", "C", "N", "O"],
    "descriptor": {
        "type": "se_e2_a",
        "sel": [3, 3, 3, 3],
        "rcut_smth": 0.50,
        "rcut": 4.00,
        "neuron": [25, 50, 100],
        "resnet_dt": False,
        "axis_neuron": 16,
        "seed": 1,
    },
    "fitting_net": {
        "type": "property",
        "task_dim": 3,
        "property_name": "band_property",
        "neuron": [24, 24, 24],
        "resnet_dt": True,
        "intensive": True,
        "seed": 1,
    },
}


@pytest.mark.parametrize("config", [model_dpa2, model_hybrid], ids=["dpa2", "hybrid"])
def test_direct_force_symmetries(config: dict) -> None:
    """Check the force head independently of energy derivatives."""
    params = copy.deepcopy(config)
    params["fitting_net"]["type"] = "direct_force_ener"
    model = get_model(params).to(env.DEVICE)
    generator = torch.Generator(device=env.DEVICE).manual_seed(GLOBAL_SEED)
    atype = torch.tensor([[0, 0, 0, 1, 1]], dtype=torch.long, device=env.DEVICE)
    rotation = torch.tensor(
        special_ortho_group.rvs(3, random_state=GLOBAL_SEED),
        dtype=dtype,
        device=env.DEVICE,
    )
    eye = torch.eye(3, device=env.DEVICE, dtype=dtype)
    cell = torch.rand((1, 3, 3), dtype=dtype, device=env.DEVICE, generator=generator)
    cell = cell + cell.mT + 5.0 * eye
    frac = torch.rand((1, 5, 3), dtype=dtype, device=env.DEVICE, generator=generator)
    coord = frac @ cell
    ref = model(coord, atype, cell)

    perm = [1, 0, 4, 3, 2]
    reordered = model(coord[:, perm], atype[:, perm], cell)
    torch.testing.assert_close(
        reordered["energy"], ref["energy"], rtol=1e-10, atol=1e-10
    )
    torch.testing.assert_close(
        reordered["force"], ref["force"][:, perm], rtol=1e-10, atol=1e-10
    )

    shifted = model((frac + 0.5).remainder(1.0) @ cell, atype, cell)
    for key in ("energy", "force"):
        torch.testing.assert_close(shifted[key], ref[key], rtol=1e-7, atol=1e-7)

    # Rotate the periodic cell with the atoms, then rotate an isolated cluster
    # about a fixed point while holding the cell fixed.
    cluster = 2.0 * frac
    box = (10.0 * eye).unsqueeze(0)
    for original, rotated in (
        (ref, model(coord @ rotation, atype, cell @ rotation)),
        (model(cluster + 4.0, atype, box), model(cluster @ rotation + 4.0, atype, box)),
    ):
        torch.testing.assert_close(
            rotated["energy"], original["energy"], rtol=1e-10, atol=1e-10
        )
        torch.testing.assert_close(
            rotated["force"], original["force"] @ rotation, rtol=1e-10, atol=1e-10
        )
