#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Generate the DPA4 graph archive and eager references for C++ and LAMMPS."""

from __future__ import (
    annotations,
)

import copy
import os
from typing import (
    TYPE_CHECKING,
)

import numpy as np

from ...data import (
    nio,
    water,
)
from ...models.dpa4 import (
    dpa4_model_config,
    jitter_zero_arrays,
)
from ...paths import (
    model_dir,
)
from .gen_common import (
    prepare_runtime,
    write_expected_ref,
)

if TYPE_CHECKING:
    from deepmd.execution.bindings.models import (
        BaseModel,
    )
    from deepmd.infer import (
        DeepPot,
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
    archive = model_dir(create=True) / "deeppot_dpa4_graph.pt2"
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

    prepare_runtime()

    from deepmd.execution.bindings.factory import (
        get_model,
    )
    from deepmd.execution.bindings.models import (
        BaseModel,
    )
    from deepmd.export.serialization import (
        deserialize_to_file,
        serialize_from_file,
    )
    from deepmd.infer import (
        DeepPot,
    )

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
    }
    deserialize_to_file(str(archive), data, do_atomic_virial=True, lower_kind="graph")
    portable = serialize_from_file(str(archive))
    assert portable["lower_input_kind"] == "graph"
    restored = BaseModel.deserialize(portable["model"]).to("cpu").eval()
    assert restored.get_sel() == [1]

    coord = water.COORD[None]
    atype = water.TYPE_OH - 1

    # Each atom has five neighbors inside the cutoff before periodic images.
    # The portable weights and the compiled graph must retain all of them.
    dense_atype = np.array([0, 0, 1, 1, 1, 1], dtype=np.int64)
    with DeepPot(str(archive)) as frozen:
        sections = _check_system(frozen, eager, coord, atype, 13.0, atol=1e-10, rtol=0)
        _check_system(
            frozen, restored, nio.COORDS, dense_atype, 6.0, atol=1e-8, rtol=1e-8
        )
    write_expected_ref(reference, sections, source_script=__file__)


if __name__ == "__main__":
    main()
