#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Generate the DPA4 graph archive and eager references for C++ and LAMMPS."""

from __future__ import (
    annotations,
)

import copy
import os
import sys
from pathlib import (
    Path,
)
from typing import (
    TYPE_CHECKING,
)

import numpy as np

# The standalone generator shares the model and weights with the Python tests.
_BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(_BASE.parents[2]))
sys.path.insert(0, str(_BASE.parent))

from dpa4_fixtures import (
    dpa4_model_config,
    jitter_zero_arrays,
)
from gen_common import (
    ensure_inductor_compiler,
    load_custom_ops,
    write_expected_ref,
)

if TYPE_CHECKING:
    from deepmd.infer import (
        DeepPot,
    )
    from deepmd.pt_expt.model.model import (
        BaseModel,
    )


def _check_system(
    frozen: DeepPot,
    eager: BaseModel,
    coord: np.ndarray,
    atype: np.ndarray,
    box_length: float,
    *,
    atol: float,
    rtol: float,
) -> dict[str, dict[str, np.ndarray]]:
    """Compare all graph outputs with eager inference in both boundary conditions."""
    import torch

    box = (box_length * np.eye(3)).reshape(1, 9)
    keys = ("energy", "force", "virial", "atom_energy", "atom_virial")
    sections = {}
    for label, cell in (("pbc", box), ("nopbc", None)):
        result = eager(
            torch.from_numpy(coord),
            torch.from_numpy(atype[None]),
            box=None if cell is None else torch.from_numpy(cell),
            do_atomic_virial=True,
        )
        expected = {k: result[k].detach().numpy() for k in keys}
        assert np.max(np.abs(expected["force"])) > 1e-6
        observed = frozen.eval(coord, cell, atype, atomic=True)
        for key, value in zip(keys, observed, strict=True):
            assert np.isfinite(expected[key]).all(), f"{label}: {key}"
            np.testing.assert_allclose(
                value, expected[key], atol=atol, rtol=rtol, err_msg=f"{label}: {key}"
            )
        sections[label] = {
            "expected_e": expected["atom_energy"][0, :, 0],
            "expected_f": expected["force"][0],
            "expected_v": expected["atom_virial"][0],
        }
    return sections


def main() -> None:
    archive = _BASE / "deeppot_dpa4_graph.pt2"
    reference = archive.with_suffix(".expected")
    # LeakSanitizer can crash the AOTInductor backward kernel. A reused
    # workspace must not expose a prior archive to the sanitizer tests.
    if (
        os.environ.get("DP_GEN_UNDER_SANITIZER") == "lsan"
        or "lsan" in os.environ.get("LD_PRELOAD", "").lower()
    ):
        archive.unlink(missing_ok=True)
        reference.unlink(missing_ok=True)
        print("Skipping DPA4 graph export under LeakSanitizer.")  # noqa: T201
        return

    from deepmd.infer import (
        DeepPot,
    )
    from deepmd.pt_expt.export.serialization import (
        deserialize_to_file,
        serialize_from_file,
    )
    from deepmd.pt_expt.model.get_model import (
        get_model,
    )
    from deepmd.pt_expt.model.model import (
        BaseModel,
    )

    ensure_inductor_compiler()
    load_custom_ops()

    # Activate the residual projections and output biases so the fixture
    # exercises both message passing and the atomic energy offsets.
    config = dpa4_model_config()
    model = get_model(copy.deepcopy(config)).to("cpu").eval()
    weights = jitter_zero_arrays(model.serialize(), np.random.default_rng(20240615))
    eager = BaseModel.deserialize(copy.deepcopy(weights)).to("cpu").eval()
    assert eager.get_sel() == [20]

    # Several atoms have multiple neighbors within 4 angstrom even without
    # periodic images. The full graph must give the same result for sel=1
    # as the eager model with sel=20.
    config["descriptor"]["sel"] = 1
    weights["descriptor"]["config"]["sel"] = [1]
    data = {
        "model": weights,
        "model_def_script": config,
        "backend": "dpmodel",
        "software": "deepmd-kit",
        "version": "3.0.0",
    }
    deserialize_to_file(str(archive), data, do_atomic_virial=True, lower_kind="graph")
    portable = serialize_from_file(str(archive))
    assert portable["lower_input_kind"] == "graph"
    restored = BaseModel.deserialize(portable["model"]).to("cpu").eval()
    assert restored.get_sel() == [1]

    coord = np.array(
        [
            [12.83, 2.56, 2.18],
            [12.09, 2.87, 2.74],
            [0.25, 3.32, 1.68],
            [3.36, 3.00, 1.81],
            [3.51, 2.51, 2.60],
            [4.27, 3.22, 1.56],
        ]
    )[None]
    atype = np.array([0, 1, 1, 0, 1, 1], dtype=np.int64)

    # Each atom has five neighbors inside the cutoff before periodic images.
    # The portable weights and the compiled graph must retain all of them.
    dense_coord = np.array(
        [
            [1.0, 1.0, 1.0],
            [3.2, 1.4, 1.1],
            [1.3, 1.8, 1.0],
            [0.4, 1.2, 1.6],
            [3.6, 2.0, 1.3],
            [3.4, 0.7, 1.7],
        ]
    )[None]
    dense_atype = np.array([0, 0, 1, 1, 1, 1], dtype=np.int64)
    with DeepPot(str(archive)) as frozen:
        sections = _check_system(frozen, eager, coord, atype, 13.0, atol=1e-10, rtol=0)
        _check_system(
            frozen, restored, dense_coord, dense_atype, 6.0, atol=1e-8, rtol=1e-8
        )
    write_expected_ref(
        reference, sections, source_script="source/tests/infer/gen_dpa4.py"
    )


if __name__ == "__main__":
    main()
