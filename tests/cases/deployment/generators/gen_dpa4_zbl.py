#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Generate a DPA4 graph archive with analytical ZBL bridging.

The learned term exchanges ghost features through the embedded communication
program. A close Ni-Ni pair activates the repulsion and contact clamp. The
reference file includes a six-atom periodic cell and isolated cluster for
C++ and a larger cell for LAMMPS.
"""

import numpy as np

from ...data import (
    nio,
)
from ...models.dpa4 import (
    nio_model_config,
)
from ...paths import (
    model_dir,
)
from .gen_common import (
    archive_entries,
    model_record,
    prepare_runtime,
    write_expected_ref,
)

ZBL_CONFIG = {**nio_model_config(), "bridging_method": "ZBL"}
_JITTER_SEED = 20260725


def main() -> None:
    prepare_runtime()

    from deepmd.export.serialization import (
        deserialize_to_file,
    )
    from deepmd.infer import (
        DeepPot,
    )

    archive = model_dir(create=True) / "deeppot_dpa4_zbl_graph.pt2"
    data = model_record(ZBL_CONFIG, jitter_seed=_JITTER_SEED)
    print(f"Exporting to {archive}")  # noqa: T201
    deserialize_to_file(str(archive), data, do_atomic_virial=True, lower_kind="graph")
    md, names = archive_entries(archive)
    assert md["type_map"] == ZBL_CONFIG["type_map"]
    assert md["lower_input_kind"] == "graph"
    assert md["has_comm_artifact"] is True
    assert "model/data/deepmd/forward_lower_with_comm.pt2" in names

    sections = {"system": nio.system(nio.ZBL_COORDS, spin=False)}
    with DeepPot(str(archive)) as dp:
        for name, cell in (("pbc", nio.CELL), ("nopbc", None)):
            e, f, v, ae, av = dp.eval(nio.ZBL_COORDS, cell, nio.ATYPES, atomic=True)
            assert np.isfinite(e).all(), f"{name}: non-finite energy"
            assert np.isfinite(f).all(), f"{name}: non-finite force"
            assert np.max(np.abs(f)) > 1e-3, (
                "Expected a nonzero force for the close Ni-Ni pair."
            )
            sections[name] = {
                "expected_e": ae[0, :, 0],
                "expected_f": f[0],
                "expected_tot_v": v[0],
                "expected_atom_v": av[0],
            }
        # The larger LAMMPS cell keeps images outside the ghost cutoff.
        box = (np.eye(3) * 13.0).reshape(1, 9)
        e, f, _, ae, av = dp.eval(nio.ZBL_COORDS, box, nio.ATYPES, atomic=True)
        sections["lammps"] = {"e": e, "f": f, "ae": ae, "av": av}
    write_expected_ref(archive.with_suffix(".expected"), sections, __file__)


if __name__ == "__main__":
    main()
