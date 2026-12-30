#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Generate the native-spin DPA4 archive with analytical ZBL bridging.

The graph combines learned and analytical energies. Only the learned term
uses the magnetic moments and exchanges features through the main graph's
halo plan. The close Ni-Ni pair exercises both spin and short-range forces.
Fixed seeds perturb the zero-initialized projections so the learned term
contributes a measurable magnetic force.

The six-atom C++ references cover the periodic cell and isolated cluster.
A separate four-atom LAMMPS reference places the close pair inside the
bridging transition region.
"""

import copy

import numpy as np

from ...data import (
    nio,
)
from ...models.dpa4 import (
    native_spin_config,
)
from ...paths import (
    model_dir,
)
from ...reference.zbl import (
    ZBLReference,
)
from .gen_common import (
    model_record,
    prepare_runtime,
    write_expected_ref,
)
from .native_spin import (
    check_native_spin_metadata,
    lammps_reference,
    nio_reference,
)

SPIN_ZBL_CONFIG = {**native_spin_config(), "bridging_method": "ZBL"}
_JITTER_SEED = 20260727


def _assert_zbl_term_is_active(model_dict: dict) -> float:
    """Compare the gas-phase energy increment with an independent pair sum."""
    from deepmd.dpmodel.model.base_model import (
        BaseModel,
    )
    from deepmd.dpmodel.model.native_spin_model import (
        NativeSpinEnergyModel,
    )

    model = BaseModel.deserialize(copy.deepcopy(model_dict))
    learned_only = NativeSpinEnergyModel(
        atomic_model_=model.atomic_model.models[0], spin=model.spin
    )
    inputs = (nio.ZBL_COORDS, nio.ATYPES[None], nio.SPINS)
    e_bridged = float(model.call(*inputs)["energy"].item())
    e_learned = float(learned_only.call(*inputs)["energy"].item())
    delta = e_bridged - e_learned
    reference = ZBLReference(SPIN_ZBL_CONFIG["type_map"], truncation=1.1)
    zbl_energy = reference.total(nio.ZBL_COORDS[0], nio.ATYPES)
    assert abs(e_learned) > 1e-6, f"Weak learned energy {e_learned:.3e}"
    assert abs(delta) > 1e-3, f"Weak ZBL energy increment {delta:.3e}"
    np.testing.assert_allclose(delta, zbl_energy, rtol=1e-10, atol=1e-10)
    return e_bridged


def main() -> None:
    prepare_runtime()

    from deepmd.export.serialization import (
        deserialize_to_file,
    )
    from deepmd.infer import (
        DeepPot,
    )

    archive = model_dir(create=True) / "deeppot_dpa4_spin_zbl_graph.pt2"
    data = model_record(SPIN_ZBL_CONFIG, jitter_seed=_JITTER_SEED)
    e_gas_eager = _assert_zbl_term_is_active(data["model"])
    print(f"Exporting to {archive}")  # noqa: T201
    deserialize_to_file(str(archive), data, do_atomic_virial=True, lower_kind="graph")
    check_native_spin_metadata(archive, [], message_passing=True)

    with DeepPot(str(archive)) as dp:
        assert dp.has_spin
        pbc, _ = nio_reference(dp, nio.ZBL_COORDS, nio.CELL, "PBC")
        nopbc, _ = nio_reference(dp, nio.ZBL_COORDS, None, "isolated")
        lammps = lammps_reference(dp)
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
