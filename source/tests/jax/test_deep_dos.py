# SPDX-License-Identifier: LGPL-3.0-or-later
"""Global-DOS-only inference on the JAX backend (StableHLO export).

Mirrors the dpmodel DOS inference test.  The JAX evaluator wraps an ``HLO``
object with no live model, so ``numb_dos`` must be carried through the StableHLO
export for ``DeepDOS.eval`` to reshape the reduced DOS output correctly.
"""

from pathlib import (
    Path,
)

import numpy as np

from deepmd.dpmodel.model.model import get_model as get_model_dp
from deepmd.infer.deep_dos import (
    DeepDOS,
)
from deepmd.jax.utils.serialization import (
    deserialize_to_file,
    serialize_from_file,
)


def _dos_model_config() -> dict:
    return {
        "type_map": ["O", "H"],
        "descriptor": {
            "type": "se_e2_a",
            "sel": [20, 20],
            "rcut_smth": 1.8,
            "rcut": 6.0,
            "neuron": [2, 4, 8],
            "resnet_dt": False,
            "axis_neuron": 8,
            "precision": "float64",
            "type_one_side": True,
            "seed": 1,
        },
        "fitting_net": {
            "type": "dos",
            "numb_dos": 2,
            "neuron": [4, 4, 4],
            "resnet_dt": True,
            "numb_fparam": 0,
            "precision": "float64",
            "seed": 1,
        },
    }


def test_global_dos_only(tmp_path: Path) -> None:
    """StableHLO carries the DOS width and neighbor selection through export."""
    config = _dos_model_config()
    model = get_model_dp(config)
    path = tmp_path / "dos.hlo"
    deserialize_to_file(
        str(path),
        {"model": model.serialize(), "model_def_script": {"model": config}},
    )
    assert serialize_from_file(str(path))["lower_input_kind"] == "nlist"
    dp = DeepDOS(str(path))
    assert dp.get_numb_dos() == 2
    assert dp.deep_eval.dp.get_nnei() == sum(config["descriptor"]["sel"])
    coords = np.random.default_rng(0).random([1, 6, 3]) * 4.0
    cells = (np.eye(3) * 10.0).reshape(1, 9)
    atypes = np.array([[0, 1, 1, 0, 1, 1]], dtype=np.int32)
    (dos,) = dp.eval(coords, cells, atypes, atomic=False)
    assert dos.shape == (1, 2)
    assert np.isfinite(dos).all()
