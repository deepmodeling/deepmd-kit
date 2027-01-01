#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Generate the native-spin DPA4 archive with analytical ZBL bridging.

The graph combines learned and analytical energies. Only the learned term
uses the magnetic moments. The close Ni-Ni pair exercises both spin and short-range forces.
Fixed seeds perturb the zero-initialized projections so the learned term
contributes a measurable magnetic force.

The six-atom C++ references cover the periodic cell and isolated cluster.
In the four-atom LAMMPS reference, the Ni-Ni separation is below the
threshold where the learned radial input becomes constant. The analytical
repulsion still varies with distance.
"""

import numpy as np

from tests.cases.data import (
    nio,
)
from tests.cases.model_inputs.dpa4 import (
    native_spin_config,
)
from tests.support.deployment.artifacts.expected import (
    write_expected_ref,
)
from tests.support.deployment.artifacts.paths import (
    model_dir,
)
from tests.support.deployment.artifacts.source import (
    model_record,
)
from tests.support.deployment.energy.dpa4_zbl import (
    gas_phase_energy,
)
from tests.support.deployment.spin.native_spin import (
    freeze_native_spin,
    lammps_reference,
    nio_reference,
)

SPIN_ZBL_CONFIG = {**native_spin_config(), "bridging_method": "ZBL"}
_JITTER_SEED = 20260727


def main() -> None:
    from deepmd.infer import (
        open_session,
    )

    archive = model_dir(create=True) / "deeppot_dpa4_spin_zbl_graph.pt2"
    data = model_record(SPIN_ZBL_CONFIG, jitter_seed=_JITTER_SEED)
    e_gas_eager = gas_phase_energy(data)
    freeze_native_spin(data, archive)

    with open_session(archive) as session:
        pbc, _ = nio_reference(session, nio.ZBL_COORDS, nio.CELL, "PBC")
        nopbc, _ = nio_reference(session, nio.ZBL_COORDS, None, "isolated")
        lammps = lammps_reference(session)
    for label, arrays in (("PBC", pbc), ("isolated", nopbc)):
        magnitude = np.max(np.abs(arrays["expected_f"]))
        assert magnitude > 1e-3, f"{label}: weak Ni-Ni repulsion {magnitude:.3e}"

    np.testing.assert_allclose(
        np.sum(nopbc["expected_e"]),
        e_gas_eager,
        rtol=1e-10,
        atol=0.0,
        err_msg="Frozen and eager gas-phase energies differ.",
    )
    write_expected_ref(
        archive.with_suffix(".expected"),
        sections={
            "system": nio.system(nio.ZBL_COORDS),
            "pbc": pbc,
            "nopbc": nopbc,
            "lammps": lammps,
        },
        source_script=__file__,
    )


if __name__ == "__main__":
    main()
