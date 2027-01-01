# SPDX-License-Identifier: LGPL-3.0-or-later
import json
from pathlib import (
    Path,
)

import numpy as np
import paddle
import pytest
from scipy.stats import (
    special_ortho_group,
)

from deepmd.data.reader import (
    DeepmdData,
)
from deepmd.pd.model.model import (
    BaseModel,
    get_model,
)
from deepmd.pd.utils import (
    env,
)

from ...seed import (
    GLOBAL_SEED,
)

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
        "property_name": "band_property",
        "task_dim": 3,
        "neuron": [24, 24, 24],
        "resnet_dt": True,
        "intensive": True,
        "seed": 1,
    },
}


def _predict(
    model: BaseModel,
    coord: np.ndarray,
    atype: np.ndarray,
    cell: np.ndarray,
) -> dict[str, np.ndarray]:
    prediction = model(
        coord=paddle.to_tensor(coord[None], place=env.DEVICE),
        atype=paddle.to_tensor(atype[None], place=env.DEVICE),
        box=paddle.to_tensor(cell[None], place=env.DEVICE),
    )
    return {key: prediction[key][0].numpy() for key in ("energy", "force", "virial")}


def _assert_rotation(
    reference: dict[str, np.ndarray],
    rotated: dict[str, np.ndarray],
    rotation: np.ndarray,
    *,
    rtol: float = 1e-9,
    atol: float = 1e-9,
) -> None:
    np.testing.assert_allclose(
        rotated["energy"], reference["energy"], rtol=rtol, atol=atol
    )
    np.testing.assert_allclose(
        rotated["force"], reference["force"] @ rotation, rtol=rtol, atol=atol
    )
    np.testing.assert_allclose(
        rotated["virial"].reshape(3, 3),
        rotation.T @ reference["virial"].reshape(3, 3) @ rotation,
        rtol=rtol,
        atol=atol,
    )


@pytest.mark.parametrize(
    "config", [model_se_e2_a, model_dpa1, model_dpa2], ids=["sea", "dpa1", "dpa2"]
)
def test_energy_symmetries(config: dict) -> None:
    model = get_model(config).to(env.DEVICE)
    rng = np.random.default_rng(GLOBAL_SEED)
    cell = rng.random((3, 3))
    cell = cell + cell.T + 5.0 * np.eye(3)
    frac = rng.random((5, 3))
    coord = frac @ cell
    atype = np.array([0, 0, 0, 1, 1], dtype=np.int64)
    reference = _predict(model, coord, atype, cell)

    perm = [1, 0, 4, 3, 2]
    reordered = _predict(model, coord[perm], atype[perm], cell)
    shifted = _predict(model, ((frac + 0.5) % 1.0) @ cell, atype, cell)
    for key, value in reference.items():
        expected = value[perm] if key == "force" else value
        np.testing.assert_allclose(reordered[key], expected, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(shifted[key], value, rtol=1e-7, atol=1e-7)

    rotation = special_ortho_group.rvs(3, random_state=GLOBAL_SEED)
    rotated = _predict(model, coord @ rotation, atype, cell @ rotation)
    _assert_rotation(reference, rotated, rotation)

    # Keep periodic images beyond the cutoff when rotating only the cluster.
    cluster = 2.0 * frac
    box = 10.0 * np.eye(3)
    _assert_rotation(
        _predict(model, cluster + 4.0, atype, box),
        _predict(model, cluster @ rotation + 4.0, atype, box),
        rotation,
    )


def test_water_rotation() -> None:
    """Check the loader's atom ordering and flat cell layout on a water frame."""
    water = Path(__file__).parent / "water"
    with (water / "se_e2_a.json").open() as f:
        config = json.load(f)["model"]
    data = DeepmdData(str(water / "data/data_0"), type_map=config["type_map"])
    frame = data.get_item_paddle(0)
    model = get_model(config).to(env.DEVICE)
    rotation = special_ortho_group.rvs(3, random_state=GLOBAL_SEED)
    reference = _predict(model, frame["coord"], frame["atype"], frame["box"])
    rotated = _predict(
        model,
        frame["coord"] @ rotation,
        frame["atype"],
        (frame["box"].reshape(3, 3) @ rotation).reshape(9),
    )
    _assert_rotation(reference, rotated, rotation, rtol=1e-7, atol=0.0)
    virial = reference["virial"].reshape(3, 3)
    np.testing.assert_allclose(virial, virial.T)
