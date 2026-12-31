# SPDX-License-Identifier: LGPL-3.0-or-later
"""Small DPA models and DeePMD systems shared by adaptation tests."""

from pathlib import (
    Path,
)
from unittest.mock import (
    Mock,
)

import numpy as np
import pytest

_MINIMAL_DPA3_CONFIG = {
    "type_map": ["H", "O"],
    "descriptor": {
        "type": "dpa3",
        "repflow": {
            "n_dim": 16,
            "e_dim": 8,
            "a_dim": 4,
            "nlayers": 2,
            "e_rcut": 4.0,
            "e_rcut_smth": 3.5,
            "e_sel": 10,
            "a_rcut": 3.0,
            "a_rcut_smth": 2.5,
            "a_sel": 5,
            "axis_neuron": 2,
            "skip_stat": True,
            "a_compress_rate": 1,
            "a_compress_e_rate": 2,
            "a_compress_use_split": True,
            "update_angle": True,
            "smooth_edge_update": True,
            "use_dynamic_sel": True,
            "sel_reduce_factor": 10.0,
            "update_style": "res_residual",
            "update_residual": 0.1,
            "update_residual_init": "const",
            "n_multi_edge_message": 1,
            "optim_update": True,
            "use_exp_switch": True,
        },
        "activation_function": "silu",
        "precision": "float64",
        "use_tebd_bias": False,
        "concat_output_tebd": False,
        "exclude_types": [],
        "env_protection": 0.0,
        "trainable": True,
        "use_econf_tebd": False,
    },
    "fitting_net": {
        "type": "ener",
        "neuron": [16, 16],
        "activation_function": "tanh",
        "precision": "float64",
        "resnet_dt": True,
        "seed": 23,
        "numb_fparam": 0,
        "numb_aparam": 0,
    },
}


@pytest.fixture
def pretrained(tmp_path: Path) -> str:
    """Create two different descriptors so selecting the first task is observable."""
    import torch

    from deepmd.execution.bindings.factory import (
        get_model,
    )
    from deepmd.execution.bindings.state import (
        ModelState,
    )

    params = {}
    for seed, task in enumerate(("first", "selected"), start=1):
        params[task] = {
            **_MINIMAL_DPA3_CONFIG,
            "descriptor": {**_MINIMAL_DPA3_CONFIG["descriptor"], "seed": seed},
        }
    params["first"]["type_map"] = ["O", "H"]
    params["first"]["descriptor"].update(
        add_chg_spin_ebd=True, default_chg_spin=[0.0, 1.0], concat_output_tebd=True
    )
    params["first"]["fitting_net"] = {
        **_MINIMAL_DPA3_CONFIG["fitting_net"],
        "numb_fparam": 1,
        "numb_aparam": 1,
    }
    params["selected"]["model_branch_alias"] = ["Source"]
    params["selected"]["descriptor"]["exclude_types"] = [[0, 0]]
    params["selected"]["pair_exclude_types"] = [[1, 1]]
    models = {name: get_model(config) for name, config in params.items()}
    path = tmp_path / "source.pt"
    state = ModelState(models, {"model_dict": params}).state_dict()
    torch.save({"model": state}, path)
    return str(path)


@pytest.fixture
def systems_npy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Use the opposite type order on disk and different frame counts per system."""
    monkeypatch.chdir(tmp_path)
    systems = []
    for index, distances in enumerate(([1.5, 1.7], [1.8])):
        system = tmp_path / f"system_{index}"
        data = system / "set.000"
        data.mkdir(parents=True)
        (system / "type.raw").write_text("1\n0\n")
        (system / "type_map.raw").write_text("O\nH\n")
        coords = np.zeros((len(distances), 6))
        coords[:, 3] = distances
        np.save(data / "coord.npy", coords)
        np.save(data / "box.npy", np.tile((10 * np.eye(3)).ravel(), (len(coords), 1)))
        np.save(data / "energy.npy", np.array(distances))
        np.save(data / "force.npy", np.zeros_like(coords))
        np.save(data / "gap.npy", np.array(distances)[:, None] * 2)
        systems.append(str(system))
    return systems


@pytest.fixture
def descriptor_session(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Mock:
    """Provide deterministic atomic features for independent regressor checks."""

    def descriptors(
        coords: np.ndarray, boxes: np.ndarray | None, types: np.ndarray
    ) -> np.ndarray:
        xyz = coords.reshape(len(coords), -1, 3)
        z = np.broadcast_to(types, xyz.shape[:2])[..., None]
        return np.concatenate([xyz, z, np.sin(xyz), z * xyz[..., :1]], axis=-1)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    (tmp_path / "fake.pt").touch()
    session = Mock()
    model = session.return_value
    model.get_type_map.return_value = ["Cu", "O", "H"]
    model.get_dim_fparam.return_value = 0
    model.get_dim_aparam.return_value = 0
    model.has_chg_spin_ebd.return_value = False
    model.eval_descriptor.side_effect = descriptors
    monkeypatch.setattr("deepmd.infer.DeepEval", session)
    return session
