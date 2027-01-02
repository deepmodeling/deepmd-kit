# SPDX-License-Identifier: LGPL-3.0-or-later
import copy
from pathlib import (
    Path,
)

import numpy as np
import pytest
import torch

from deepmd.dpmodel import (
    build,
)
from tests.cases.model_inputs.parameters import (
    perturb_weights,
)
from tests.cases.training.config import (
    normalize_model,
)
from tests.support.checkpoint.writing import (
    _save_pt_checkpoint,
)

_DPA4_CONFIG = {
    "type": "dpa4",
    "type_map": ["O", "H"],
    "atom_exclude_types": [1],
    "descriptor": {
        "type": "dpa4",
        "sel": 1,
        "rcut": 4.0,
        "channels": 16,
        "n_radial": 8,
        "lmax": 2,
        "mmax": 1,
        "n_blocks": 2,
        "add_chg_spin_ebd": True,
        "default_chg_spin": [0.0, 1.0],
        "precision": "float64",
        "seed": 1,
    },
    "fitting_net": {
        "type": "dpa4_ener",
        "neuron": [16],
        "numb_fparam": 1,
        "default_fparam": [0.1],
        "numb_aparam": 1,
        "precision": "float64",
        "seed": 1,
    },
}


_ATYPES = np.array([[0, 0, 1, 1, 1, 1], [0, 0, 1, 1, 1, -1]], dtype=np.int32)


_COORDS = np.array(
    [
        [
            [1.0, 1.0, 1.0],
            [3.2, 1.4, 1.1],
            [1.3, 1.8, 1.0],
            [0.4, 1.2, 1.6],
            [3.6, 2.0, 1.3],
            [3.4, 0.7, 1.7],
        ],
        [
            [1.1, 0.9, 1.0],
            [3.0, 1.5, 1.2],
            [1.4, 1.7, 0.9],
            [0.5, 1.1, 1.7],
            [3.7, 2.1, 1.2],
            [0.0, 0.0, 0.0],
        ],
    ]
)


_CELLS = np.tile((np.eye(3) * 6.0).reshape(1, 9), (2, 1))


_FPARAM = np.array([[0.3], [-0.7]])


_APARAM = np.linspace(-0.5, 0.6, _ATYPES.size).reshape(*_ATYPES.shape, 1)


_CHARGE_SPIN = np.array([[1.0, 2.0], [-1.0, 2.0]])


_FEATURES = ("descriptor", "atomic_feature", "structural_feature")


def _assert_embeddings_close(
    actual: tuple[np.ndarray, ...], expected: tuple[np.ndarray, ...], **tol: float
) -> None:
    for name, aa, ee in zip(
        ("descriptor", "atomic_feature", "structural_feature"),
        actual,
        expected,
        strict=True,
    ):
        np.testing.assert_allclose(aa, ee, err_msg=name, **tol)


@pytest.fixture(scope="module")
def dpa4_checkpoint(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A source checkpoint with both frame and atomic conditions."""
    path = tmp_path_factory.mktemp("dpa4_embedding") / "dpa4.pt"
    params = normalize_model(_DPA4_CONFIG)
    model = build(copy.deepcopy(params)).to(torch.float64)
    perturb_weights(model, seed=3, scale=0.05)
    _save_pt_checkpoint(model.eval(), params, path)
    return path


_SE_A_DESCRIPTOR = {
    "type": "se_e2_a",
    "sel": [1, 1],
    "rcut": 4.0,
    "rcut_smth": 0.5,
    "neuron": [4, 8],
    "axis_neuron": 4,
    "precision": "float64",
    "seed": 1,
}
